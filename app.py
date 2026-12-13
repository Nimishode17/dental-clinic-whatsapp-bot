"""Dental clinic WhatsApp front desk: bot + reminders + treatment follow-ups + weekly report."""
import hashlib
import hmac
import json
import logging
import os
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import anthropic
import gspread
import httpx
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, Response

log = logging.getLogger("clinicbot")
logging.basicConfig(level=logging.INFO)

IST = ZoneInfo("Asia/Kolkata")
GRAPH = "https://graph.facebook.com/v21.0"
MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
FOLLOWUP_GAPS_DAYS = [3, 7, 14]  # nudge 1, 2, 3 after last visit / last nudge
ACTIVE = {"Requested", "Confirmed"}
STOP_WORDS = {"stop", "unsubscribe", "band karo", "बंद करो", "रोकें"}

app = FastAPI()
ai = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
HISTORY: dict[str, list[dict]] = {}  # per-phone chat memory (resets on restart; fine for pilots)
SEEN: set[str] = set()  # WhatsApp message ids already handled (Meta retries)


def env(name: str) -> str:
    return os.environ[name]


# ---------------------------------------------------------------- Google Sheet
_sheet = None


def sheet():
    global _sheet
    if _sheet is None:
        gc = gspread.service_account_from_dict(json.loads(env("GOOGLE_SERVICE_ACCOUNT_JSON")))
        _sheet = gc.open_by_key(env("SHEET_ID"))
    return _sheet


def rows(tab: str) -> list[dict]:
    return sheet().worksheet(tab).get_all_records()


def append(tab: str, row: dict) -> None:
    ws = sheet().worksheet(tab)
    headers = ws.row_values(1)
    ws.append_row([row.get(h, "") for h in headers], value_input_option="USER_ENTERED")


def set_cell(tab: str, record_index: int, col: str, value) -> None:
    """record_index is the 0-based index in rows(tab); sheet row = index + 2 (header is row 1)."""
    ws = sheet().worksheet(tab)
    ws.update_cell(record_index + 2, ws.row_values(1).index(col) + 1, value)


def config() -> dict:
    return {str(r["key"]).strip(): str(r["value"]).strip() for r in rows("Config") if r.get("key")}


def log_event(kind: str, phone: str = "") -> None:
    # Counts only, no message text: keeps patient data minimal (DPDP).
    append("Log", {"timestamp": now().isoformat(timespec="seconds"), "event": kind, "phone_last4": str(phone)[-4:]})


def now() -> datetime:
    return datetime.now(IST)


def norm_phone(p) -> str:
    d = re.sub(r"\D", "", str(p))
    return "91" + d if len(d) == 10 else d


def parse_date(s) -> date | None:
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(str(s).strip(), fmt).date()
        except ValueError:
            pass
    return None


def opted_out(phone: str) -> bool:
    return any(norm_phone(r["phone"]) == phone for r in rows("OptOut"))


# ---------------------------------------------------------------- WhatsApp send
def _post(payload: dict) -> bool:
    r = httpx.post(
        f"{GRAPH}/{env('WA_PHONE_NUMBER_ID')}/messages",
        headers={"Authorization": f"Bearer {env('WA_TOKEN')}"},
        json={"messaging_product": "whatsapp", **payload},
        timeout=20,
    )
    if r.status_code >= 300:
        log.error("WhatsApp send failed %s %s", r.status_code, r.text)
    return r.status_code < 300


def send_text(to: str, body: str) -> bool:
    return _post({"to": to, "type": "text", "text": {"body": body[:4000]}})


def send_template(to: str, name: str, params: list[str], lang: str = "en") -> bool:
    """Templates are required for any message sent outside the 24h customer-service window."""
    return _post({
        "to": to,
        "type": "template",
        "template": {
            "name": name,
            "language": {"code": lang},
            "components": [{"type": "body", "parameters": [{"type": "text", "text": str(p)} for p in params]}],
        },
    })


# ---------------------------------------------------------------- Bot brain
TOOLS = [
    {
        "name": "book_appointment",
        "description": "Request an appointment. Staff confirm it afterwards. Only call once you have name, date, time and reason.",
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_name": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time": {"type": "string", "description": "HH:MM, 24-hour"},
                "reason": {"type": "string", "description": "e.g. check-up, cleaning, tooth pain, root canal follow-up"},
            },
            "required": ["patient_name", "date", "time", "reason"],
        },
    },
    {
        "name": "cancel_appointment",
        "description": "Cancel this patient's upcoming appointment.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "request_callback",
        "description": "Ask clinic staff to call the patient: use for anything you cannot answer from the clinic info, complaints, or costs of specific treatments.",
        "input_schema": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]},
    },
]


def system_prompt() -> str:
    c = config()
    info = "\n".join(f"- {k}: {v}" for k, v in c.items())
    return f"""You are the WhatsApp front-desk assistant of {c.get('clinic_name', 'a dental clinic')} in India.
Today is {now().strftime('%A, %Y-%m-%d, %H:%M')} IST.

Reply in the patient's language: Hindi (Devanagari), English, or Hinglish (Hindi in Roman letters). Match their script and tone.
Keep replies short (2-4 lines), warm, plain. No markdown.

You can: answer questions using ONLY the clinic info below, book/cancel appointments with the tools, and request a callback.
You must NOT: give diagnosis, treatment advice, medicine or dosage advice, or quote prices that are not listed. For those, call request_callback and say the clinic team will call soon.
If the patient describes severe pain with swelling, bleeding that will not stop, trouble breathing/swallowing, or injury: tell them to call the clinic now at {c.get('phone', 'the clinic number')} or go to the nearest hospital emergency. Do not try to handle it in chat.
Before booking, confirm name, date, time and reason. Say the booking is a request that staff will confirm shortly.

Clinic info:
{info}"""


def run_tool(name: str, args: dict, phone: str) -> str:
    c = config()
    if name == "book_appointment":
        d = parse_date(args.get("date", ""))
        if not d or d < now().date():
            return "Invalid or past date. Ask the patient for a valid future date."
        if not re.fullmatch(r"\d{1,2}:\d{2}", args.get("time", "")):
            return "Invalid time. Ask for a time like 17:30."
        slots = int(c.get("parallel_slots", 1) or 1)
        taken = sum(
            1 for r in rows("Appointments")
            if str(r["date"]) == d.isoformat() and str(r["time"]).zfill(5) == args["time"].zfill(5) and r["status"] in ACTIVE
        )
        if taken >= slots:
            return "That slot is already taken. Offer the patient another time."
        append("Appointments", {
            "created_at": now().isoformat(timespec="seconds"), "patient_name": args["patient_name"], "phone": phone,
            "date": d.isoformat(), "time": args["time"].zfill(5), "reason": args["reason"],
            "status": "Requested", "reminder_sent": "", "source": "bot",
        })
        log_event("booking_requested", phone)
        return "Booking request saved. Staff will confirm."
    if name == "cancel_appointment":
        today = now().date().isoformat()
        for i, r in enumerate(rows("Appointments")):
            if norm_phone(r["phone"]) == phone and r["status"] in ACTIVE and str(r["date"]) >= today:
                set_cell("Appointments", i, "status", "Cancelled")
                log_event("cancelled", phone)
                return f"Cancelled the appointment on {r['date']} {r['time']}."
        return "No upcoming appointment found for this number."
    if name == "request_callback":
        append("Callbacks", {"created_at": now().isoformat(timespec="seconds"), "phone": phone,
                             "topic": args.get("topic", ""), "done": ""})
        log_event("callback_requested", phone)
        return "Callback request logged."
    return "Unknown tool."


def answer(phone: str, text: str) -> str:
    hist = HISTORY.setdefault(phone, [])
    hist.append({"role": "user", "content": text})
    del hist[:-12]
    while hist and hist[0]["role"] != "user":
        hist.pop(0)
    msgs = list(hist)
    out = ""
    for _ in range(4):
        r = ai.messages.create(model=MODEL, max_tokens=500, system=system_prompt(), tools=TOOLS, messages=msgs)
        if r.stop_reason != "tool_use":
            out = "".join(b.text for b in r.content if b.type == "text").strip()
            break
        msgs.append({"role": "assistant", "content": r.content})
        results = [
            {"type": "tool_result", "tool_use_id": b.id, "content": run_tool(b.name, b.input, phone)}
            for b in r.content if b.type == "tool_use"
        ]
        msgs.append({"role": "user", "content": results})
    out = out or "Sorry, I could not process that. Our team will get back to you shortly."
    hist.append({"role": "assistant", "content": out})
    return out


def handle_message(msg: dict) -> None:
    mid, phone = msg.get("id"), msg.get("from")
    if mid in SEEN:
        return
    SEEN.add(mid)
    log_event("inbound", phone)
    if msg.get("type") != "text":
        send_text(phone, "Please send a text message. / कृपया टेक्स्ट मैसेज भेजें।")
        return
    text = msg["text"]["body"].strip()
    if text.lower() in STOP_WORDS:
        append("OptOut", {"phone": phone, "date": now().date().isoformat()})
        send_text(phone, "You will no longer get reminders from us. Reply anytime to chat again.")
        return
    if text.lower() in {"start", "subscribe"}:
        # Re-subscribe is a manual sheet edit; keep the bot simple and honest.
        send_text(phone, "Please ask the clinic desk to turn reminders back on.")
        return
    send_text(phone, answer(phone, text))
    log_event("bot_reply", phone)


# ---------------------------------------------------------------- Webhook
@app.get("/webhook")
def verify(request: Request):
    q = request.query_params
    if q.get("hub.mode") == "subscribe" and q.get("hub.verify_token") == env("WA_VERIFY_TOKEN"):
        return Response(q.get("hub.challenge", ""), media_type="text/plain")
    raise HTTPException(403)


@app.post("/webhook")
async def inbound(request: Request, bg: BackgroundTasks, x_hub_signature_256: str = Header("")):
    raw = await request.body()
    expected = "sha256=" + hmac.new(env("WA_APP_SECRET").encode(), raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, x_hub_signature_256):
        raise HTTPException(403)
    for entry in json.loads(raw).get("entry", []):
        for ch in entry.get("changes", []):
            for m in ch.get("value", {}).get("messages", []):
                bg.add_task(handle_message, m)
    return {"ok": True}


# ---------------------------------------------------------------- Scheduled jobs
def require_job_key(key: str) -> None:
    if not hmac.compare_digest(key, env("JOB_KEY")):
        raise HTTPException(403)


def run_reminders() -> dict:
    c = config()
    clinic = c.get("clinic_name", "our clinic")
    out = {"reminders": 0, "followups": 0}
    tomorrow = (now().date() + timedelta(days=1)).isoformat()
    for i, r in enumerate(rows("Appointments")):
        phone = norm_phone(r["phone"])
        if r["status"] == "Confirmed" and str(r["date"]) == tomorrow and not r["reminder_sent"] and not opted_out(phone):
            if send_template(phone, "appointment_reminder", [r["patient_name"], r["date"], r["time"], clinic]):
                set_cell("Appointments", i, "reminder_sent", now().isoformat(timespec="seconds"))
                log_event("reminder_sent", phone)
                out["reminders"] += 1
    for i, r in enumerate(rows("TreatmentPlans")):
        phone = norm_phone(r["phone"])
        n = int(r["followups_sent"] or 0)
        if r["status"] != "Pending" or n >= len(FOLLOWUP_GAPS_DAYS) or opted_out(phone):
            continue
        anchor = parse_date(r["last_followup"]) or parse_date(r["last_visit"])
        if not anchor or (now().date() - anchor).days < FOLLOWUP_GAPS_DAYS[n]:
            continue
        if send_template(phone, "treatment_followup", [r["patient_name"], r["treatment"], clinic]):
            set_cell("TreatmentPlans", i, "followups_sent", n + 1)
            set_cell("TreatmentPlans", i, "last_followup", now().date().isoformat())
            log_event("followup_sent", phone)
            out["followups"] += 1
    return out


def build_report(days: int = 7) -> dict:
    since = now() - timedelta(days=days)
    start = since.date()

    def in_window(ts) -> bool:
        try:
            return datetime.fromisoformat(str(ts)).astimezone(IST) >= since
        except ValueError:
            return False

    events = [r["event"] for r in rows("Log") if in_window(r["timestamp"])]
    appts = rows("Appointments")
    week = [a for a in appts if (parse_date(a["date"]) or date.min) >= start and (parse_date(a["date"]) or date.max) <= now().date()]
    plans = rows("TreatmentPlans")
    resumed = [p for p in plans if p["status"] in ("Resumed", "Completed") and (parse_date(p["resumed_on"]) or date.min) >= start]
    recovered = sum(float(str(p["est_value"]).replace(",", "") or 0) for p in resumed)
    return {
        "chats_handled": events.count("inbound"),
        "bookings_via_bot": events.count("booking_requested"),
        "reminders_sent": events.count("reminder_sent"),
        "no_shows": sum(1 for a in week if a["status"] == "No-show"),
        "attended": sum(1 for a in week if a["status"] == "Completed"),
        "followups_sent": events.count("followup_sent"),
        "treatments_resumed": len(resumed),
        "rupees_recovered": int(recovered),
        "still_pending": sum(1 for p in plans if p["status"] == "Pending"),
    }


def report_text(r: dict, clinic: str) -> str:
    return (
        f"Weekly report, {clinic}\n"
        f"Patient chats handled: {r['chats_handled']}\n"
        f"Bookings via WhatsApp: {r['bookings_via_bot']}\n"
        f"Reminders sent: {r['reminders_sent']} | Attended: {r['attended']} | No-shows: {r['no_shows']}\n"
        f"Follow-ups sent: {r['followups_sent']}\n"
        f"Unfinished treatments resumed: {r['treatments_resumed']} (about Rs {r['rupees_recovered']:,})\n"
        f"Still pending: {r['still_pending']}"
    )


@app.post("/jobs/reminders")
def job_reminders(x_job_key: str = Header("")):
    require_job_key(x_job_key)
    return run_reminders()


@app.post("/jobs/weekly-report")
def job_report(x_job_key: str = Header(""), send: bool = True):
    require_job_key(x_job_key)
    c = config()
    r = build_report()
    text = report_text(r, c.get("clinic_name", "Clinic"))
    if send and c.get("owner_phone"):
        send_template(norm_phone(c["owner_phone"]), "weekly_report", [
            c.get("clinic_name", "Clinic"), r["chats_handled"], r["bookings_via_bot"],
            r["no_shows"], r["treatments_resumed"], f"{r['rupees_recovered']:,}",
        ])
    return {"report": r, "text": text}


@app.get("/health")
def health():
    return {"ok": True}
