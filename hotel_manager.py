import os
import re
import sys
import time
import json
import traceback
import requests
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

load_dotenv(override=True)

BASE_URL = "https://ai-interview.azzurrohotels.com:3007/api/hotel/v1"
HOTEL_KEY = (os.getenv("HOTEL_API_KEY") or "").strip()
AI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
AI_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
if not HOTEL_KEY:
    sys.exit("HOTEL_API_KEY missing in .env")
if not AI_KEY:
    sys.exit("GEMINI_API_KEY missing in .env (get one free at https://aistudio.google.com/apikey)")

HEADERS = {"Authorization": f"Bearer {HOTEL_KEY}", "Content-Type": "application/json"}

ai = OpenAI(base_url=AI_BASE_URL, api_key=AI_KEY,
            timeout=30.0, max_retries=1)
FAST_MODEL = (os.getenv("FAST_MODEL") or "gemini-3.5-flash-lite").strip()
SMART_MODEL = (os.getenv("SMART_MODEL") or "gemini-3.5-flash").strip()

class RoomSelection(BaseModel):
    chosen_room: Optional[int] = Field(default=None, description="Room number to assign; must be one of the candidates.")
    reasoning: str = ""

class MessageAnalysis(BaseModel):
    reply_text: str = Field(description="Polite, helpful reply. NEVER promise money back or a refund.")
    topics: List[Literal[
        "room_problem", "noise", "late_arrival", "early_checkin",
        "refund", "lost_property", "safety", "question"
    ]]
    escalate: bool = Field(description="True ONLY if guest wants money back OR someone could get hurt.")
    needs_repair_room: Optional[int] = Field(default=None, description="Room number if something in their room is broken, else null.")

class NoticeApiCall(BaseModel):
    endpoint: Literal["/assign", "/clean", "/repair"]
    booking_id: Optional[str] = Field(default=None, description="Required for /assign, otherwise null")
    room: int

class NoticeAction(BaseModel):
    summary: str
    actions: List[NoticeApiCall]
    blocked_rooms: List[int] = Field(description="Rooms that must NOT be given to any guest because of the notice (empty if none).")
    unblock_after_repair: bool = Field(description="True if blocked rooms become usable again once their repair finishes.")
    max_cleaners: Optional[int] = Field(default=None, description="New number of available cleaners (1 or 2) if the notice changes it, else null.")

HOTEL_MIN = 0
_last_call = 0.0

def now_min() -> int:
    return HOTEL_MIN

def _track_time(obj):
    global HOTEL_MIN
    if isinstance(obj, dict) and isinstance(obj.get("hotel_time"), str):
        m = re.search(r"(\d{1,2}):(\d{2})", obj["hotel_time"])
        if m:
            HOTEL_MIN = int(m.group(1)) * 60 + int(m.group(2))

def _throttle():
    global _last_call
    wait = 0.22 - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()

def api_get(path: str):
    last = None
    for attempt in range(4):
        _throttle()
        try:
            res = requests.get(f"{BASE_URL}{path}", headers=HEADERS, timeout=10)
        except Exception as e:
            last = e
            time.sleep(0.4)
            continue
        if res.status_code in (500, 502, 503, 504):
            last = f"{res.status_code}"
            print(f"  .. GET {path} -> {res.status_code}, retrying ({attempt + 1}/4)")
            time.sleep(0.4 * (attempt + 1))
            continue
        if not res.ok:
            print(f"  !! GET {path} -> {res.status_code}: {res.text[:300]}")
            res.raise_for_status()
        data = res.json()
        _track_time(data)
        return data
    raise RuntimeError(f"GET {path} kept failing: {last}")

def api_post(path: str, payload: dict) -> dict:
    out = {"_ok": False}
    for attempt in range(3):
        _throttle()
        print(f"  -> POST {path} | {payload}")
        try:
            res = requests.post(f"{BASE_URL}{path}", headers=HEADERS, json=payload, timeout=10)
        except Exception as e:
            print(f"  !! POST {path} failed: {e}")
            return out
        try:
            body = res.json() if res.text else {}
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {"data": body}
        _track_time(body)
        body["_ok"] = res.ok
        out = body
        if res.status_code == 503:
            print(f"  .. 503, retrying ({attempt + 1}/3)")
            time.sleep(0.4 * (attempt + 1))
            continue
        if not res.ok:
            print(f"  !! Error {res.status_code}: {res.text[:300]}")
        return out
    return out

def unwrap(obj, key):
    if isinstance(obj, dict) and key in obj:
        return obj[key]
    return obj

AI_DEAD_UNTIL = 0.0
_ai_warned = 0.0

def ai_available() -> bool:
    return time.time() >= AI_DEAD_UNTIL

def _mark_ai_dead(e) -> bool:
    global AI_DEAD_UNTIL, _ai_warned
    msg = str(e)
    fatal = any(c in msg for c in ("402", "401", "403", "API key", "PERMISSION_DENIED"))
    rate = "429" in msg
    if not (fatal or rate):
        return False
    AI_DEAD_UNTIL = time.time() + (30 if fatal else 5)
    if fatal and time.time() - _ai_warned > 30:
        _ai_warned = time.time()
        print("\n!! AI UNAVAILABLE (key/quota problem). Using rule-based fallbacks.")
        print("!! Notices are retried, not dropped - be ready to handle them by hand.\n")
    return True

def check_ai_at_startup():
    try:
        ai.chat.completions.create(model=FAST_MODEL, max_tokens=5,
                                   messages=[{"role": "user", "content": "Say ok"}])
        print("AI check: OK")
    except Exception as e:
        print(f"AI check FAILED: {e}")
        _mark_ai_dead(e)

def ask_structured(model: str, prompt: str, schema):
    if not ai_available():
        return None
    sch = json.dumps(schema.model_json_schema())
    full = prompt + "\n\nRespond with ONLY a JSON object matching this JSON schema (no markdown, no extra text):\n" + sch
    for _ in range(2):
        try:
            c = ai.chat.completions.create(model=model, messages=[{"role": "user", "content": full}],
                                           response_format={"type": "json_object"})
            txt = (c.choices[0].message.content or "").strip()
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt).strip()
            return schema.model_validate_json(txt)
        except Exception as e:
            print(f"  [AI failed] {e}")
            if _mark_ai_dead(e) or "404" in str(e) or "NOT_FOUND" in str(e):
                return None
            time.sleep(0.5)
    return None

def get_room_tier(room_num: int) -> int:
    d = room_num % 10
    if d in (1, 2):
        return 1
    if d in (3, 4):
        return 2
    return 3

def required_tier(room_type) -> int:
    return {"single": 1, "double": 2, "family": 3}.get(str(room_type or "single").lower(), 1)

def suits(room: dict, booking: dict, blocked) -> bool:
    if room["room"] in blocked:
        return False
    if get_room_tier(room["room"]) < required_tier(booking.get("room_type")):
        return False
    if booking.get("step_free") and room.get("floor") != 1:
        return False
    return True

URGENT_WORDS = ("fire", "smoke", "gas ", "gas.", "hurt", "injur", "fell ", "fall", "blood", "spark",
                "shock", "electric", "glass", "flood", "leak", "unsafe", "danger", "burn",
                "ambulance", "emergency", "dizzy", "faint", "bleed", "slipp", "choking", "allerg")
REFUND_WORDS = ("refund", "money back", "reimburs", "compensat", "get my money", "pay me back",
                "chargeback", "charge back", "want my money", "give me back")

def is_urgent_text(text: str) -> bool:
    t = (text or "").lower() + " "
    return any(w in t for w in URGENT_WORDS)

BREAK_WORDS = ("broken", "not working", "doesn't work", "doesnt work", "won't work", "wont work",
               "stopped working", "isn't working", "isnt working", "faulty", "out of order",
               "no hot water", "no power", "no heating", "no heat", "leaking", "dripping",
               "jammed", "won't flush", "wont flush", "won't close", "won't lock", "cracked",
               "not flush", "blocked")
NOISE_WORDS = ("noise", "noisy", "loud", "music", "party", "can't sleep", "cant sleep", "shouting")
LATE_WORDS = ("arrive late", "arriving late", "late arrival", "late check", "after midnight",
              "running late", "get in late", "come in late")
EARLY_WORDS = ("early check", "check in early", "check-in early", "arrive early", "arriving early",
               "before check", "early arrival")
LOST_WORDS = ("lost", "left my", "left behind", "forgot", "misplaced", "missing my")
ROOMPROB_WORDS = ("dirty", "smell", "too cold", "too hot", "wrong room", "too small", "bed bug", "mould", "mold")

def fallback_analysis(text: str, booking: dict) -> dict:
    """Rule-based replacement for the AI. Used only when the AI is unavailable."""
    low = (text or "").lower()
    refund = any(w in low for w in REFUND_WORDS)
    urgent = is_urgent_text(text)
    broken = any(w in low for w in BREAK_WORDS)

    topics = []
    if broken or any(w in low for w in ROOMPROB_WORDS):
        topics.append("room_problem")
    if any(w in low for w in NOISE_WORDS):
        topics.append("noise")
    if any(w in low for w in LATE_WORDS):
        topics.append("late_arrival")
    if any(w in low for w in EARLY_WORDS):
        topics.append("early_checkin")
    if refund:
        topics.append("refund")
    if any(w in low for w in LOST_WORDS):
        topics.append("lost_property")
    if urgent:
        topics.append("safety")
    if not topics:
        topics.append("question")

    parts = ["Thank you for letting us know."]
    if "safety" in topics:
        parts.append("Your safety is our priority and a member of our team is acting on this right now.")
    elif broken:
        parts.append("We are sending our repair person to your room as soon as possible.")
    elif "noise" in topics:
        parts.append("We are sorry about the noise and will look into it straight away.")
    elif "late_arrival" in topics:
        parts.append("We have noted your late arrival and your room will be ready for you.")
    elif "early_checkin" in topics:
        parts.append("We will do our best to have your room ready as early as we can.")
    elif "lost_property" in topics:
        parts.append("We will ask our team to look for your item and let you know.")
    else:
        parts.append("A member of our team is looking into this and will help you.")
    if refund:
        parts.append("Please note that only a manager can approve any refund, and a manager will review your request.")

    repair_room = None
    if broken and booking and booking.get("room") is not None:
        try:
            repair_room = int(booking["room"])
        except Exception:
            repair_room = None
    return {"reply": " ".join(parts), "topics": topics,
            "escalate": bool(refund or urgent), "repair_room": repair_room}

class Manager:
    def __init__(self):
        self.after = 0
        self.seen_events = set()
        self.bookings = {}
        self.arrived_ids = set()
        self.waiting = []
        self.assign_fails = {}
        self.rooms = []
        self.repair_queue = []
        self.repair_busy_since = None
        self.cleaning_sent = {}
        self.dirty_since = {}
        self.priority_clean = []
        self.msg_queue = {}
        self.msg_order = 0
        self.notice_queue = []
        self.blocked = {}
        self.max_cleaners = 2

    def refresh_bookings(self):
        try:
            for b in unwrap(api_get("/bookings"), "bookings"):
                if isinstance(b, dict) and "booking_id" in b and b["booking_id"] not in self.bookings:
                    self.bookings[b["booking_id"]] = b
        except Exception as e:
            print(f"  refresh_bookings failed: {e}")

    def refresh_rooms(self):
        self.rooms = unwrap(api_get("/rooms"), "rooms")

    def process_event(self, ev):
        etype = ev["type"]
        data = ev.get("data", {}) or {}
        print(f"[{ev.get('occurred_at')}] Event {ev.get('event_id')}: {etype} -> {data}")

        if etype == "booking.created":
            b = data.get("booking", data)
            self.bookings[b["booking_id"]] = b
        elif etype == "booking.changed":
            bid = data.get("booking_id")
            if bid not in self.bookings:
                self.refresh_bookings()
            b = self.bookings.setdefault(bid, {"booking_id": bid})
            ch = data.get("changes")
            if isinstance(ch, dict):
                b.update(ch)
            elif "field" in data and "value" in data:
                b[data["field"]] = data["value"]
            else:
                b.update(data)
        elif etype == "booking.cancelled":
            bid = data.get("booking_id")
            if bid in self.waiting:
                self.waiting.remove(bid)
            self.bookings.pop(bid, None)
        elif etype == "guest.arrived":
            bid = data["booking_id"]
            self.arrived_ids.add(bid)
            if bid not in self.waiting:
                self.waiting.append(bid)
        elif etype == "guest.checked_out":
            bid = data.get("booking_id")
            self.bookings.pop(bid, None)
            self.arrived_ids.discard(bid)
        elif etype == "cleaning.finished":
            room = data.get("room")
            self.cleaning_sent.pop(room, None)
            self.dirty_since.pop(room, None)
        elif etype == "repair.finished":
            self.repair_busy_since = None
            room = data.get("room")
            if self.blocked.get(room) is True:
                self.blocked.pop(room, None)
        elif etype == "message.received":
            mid = data["message_id"]
            if mid not in self.msg_queue:
                self.msg_order += 1
                ev["_order"] = self.msg_order
                ev["_seen_min"] = now_min()
                self.msg_queue[mid] = ev
        elif etype == "notice":
            self.notice_queue.append({"text": data.get("text", str(data)), "attempts": 0})

    def choose_room(self, booking: dict):
        cands = [r for r in self.rooms
                 if r.get("occupied_by") is None
                 and r.get("clean", True)
                 and not r.get("cleaner_inside", False)
                 and suits(r, booking, self.blocked)]
        cands.sort(key=lambda r: (get_room_tier(r["room"]), r["room"]))
        if not cands:
            return None
        comment = (booking.get("comment") or "").strip()
        if not comment:
            return cands[0]["room"]

        prompt = f"""
Assign the best room for this hotel booking, following the guest's comment.
Booking: {json.dumps(booking)}
Available suitable clean rooms: {json.dumps(cands)}
Rules:
- Rooms ending in 1,2=single; 3,4=double; 5=family.
- Never downgrade. Prefer the exact booked room_type unless the comment needs an upgrade
  (more people/children, extra space, accessibility, etc.).
- Floor 1 is ground floor; floor 4 is the highest. Respect comments about quiet, high floor,
  low floor, etc. as best the data allows.
- If the comment does not affect which room suits the guest, choose the lowest-tier, lowest-number room.
- chosen_room MUST be one of the available room numbers.
"""
        sel = ask_structured(FAST_MODEL, prompt, RoomSelection)
        if sel is not None:
            print(f"  [AI Room Pick] {sel.chosen_room} ({sel.reasoning})")
            if sel.chosen_room in {r["room"] for r in cands}:
                return sel.chosen_room
        return cands[0]["room"]

    def assign_arrivals(self):
        for bid in list(self.waiting):
            b = self.bookings.get(bid)
            if b is None:
                self.refresh_bookings()
                b = self.bookings.get(bid)
            if b is None:
                self.assign_fails[bid] = self.assign_fails.get(bid, 0) + 1
                if self.assign_fails[bid] >= 6:
                    self.waiting.remove(bid)
                continue
            room = self.choose_room(b)
            if room is None:
                continue
            res = api_post("/assign", {"booking_id": bid, "room": room})
            if res.get("_ok"):
                b["room"] = room
                self.waiting.remove(bid)
                for r in self.rooms:
                    if r["room"] == room:
                        r["occupied_by"] = bid
            else:
                self.assign_fails[bid] = self.assign_fails.get(bid, 0) + 1
                if self.assign_fails[bid] >= 6:
                    print(f"  giving up on {bid}")
                    self.waiting.remove(bid)

    def upcoming(self):
        occupied_ids = {r.get("occupied_by") for r in self.rooms if r.get("occupied_by") is not None}
        out = []
        for bid, b in self.bookings.items():
            if bid in self.arrived_ids or bid in self.waiting or bid in occupied_ids:
                continue
            if b.get("arrival_time") is None:
                continue
            if str(b.get("status", "")).lower() in ("cancelled", "canceled", "checked_in",
                                                    "in_house", "staying", "checked_out"):
                continue
            out.append(b)
        out.sort(key=lambda b: str(b.get("arrival_time")))
        return out

    def dispatch_cleaners(self):
        now = now_min()
        for r in self.rooms:
            n = r["room"]
            if r.get("clean", True):
                self.dirty_since.pop(n, None)
                self.cleaning_sent.pop(n, None)
            else:
                self.dirty_since.setdefault(n, now)
        for n, t in list(self.cleaning_sent.items()):
            if now - t > 45:
                self.cleaning_sent.pop(n, None)

        busy = {r["room"] for r in self.rooms if r.get("cleaner_inside")} | set(self.cleaning_sent)
        dirty = [r for r in self.rooms
                 if not r.get("clean", True)
                 and r.get("occupied_by") is None
                 and not r.get("cleaner_inside")
                 and r["room"] not in self.cleaning_sent]
        if not dirty or len(busy) >= self.max_cleaners:
            return

        waiting_b = [self.bookings[b] for b in self.waiting if b in self.bookings]
        upcoming_b = self.upcoming()

        def key(r):
            n = r["room"]
            pri = 0 if n in self.priority_clean else 1
            waiting_suit = 0 if any(suits(r, b, self.blocked) for b in waiting_b) else 1
            overdue = 0 if now - self.dirty_since.get(n, now) >= 150 else 1
            up_rank = 99
            for i, b in enumerate(upcoming_b):
                if suits(r, b, self.blocked):
                    up_rank = i
                    break
            return (pri, waiting_suit, overdue, up_rank, self.dirty_since.get(n, now), n)

        dirty.sort(key=key)
        for r in dirty:
            if len(busy) >= self.max_cleaners:
                break
            res = api_post("/clean", {"room": r["room"]})
            if res.get("_ok"):
                self.cleaning_sent[r["room"]] = now
                busy.add(r["room"])
                if r["room"] in self.priority_clean:
                    self.priority_clean.remove(r["room"])

    def dispatch_repair(self):
        now = now_min()
        if self.repair_busy_since is not None and now - self.repair_busy_since > 90:
            self.repair_busy_since = None
        if self.repair_busy_since is None and self.repair_queue:
            room = self.repair_queue.pop(0)
            res = api_post("/repair", {"room": room})
            if res.get("_ok"):
                self.repair_busy_since = now

    def finalize_analysis(self, analysis, text, booking):
        low = (text or "").lower()
        refund_kw = any(w in low for w in REFUND_WORDS)
        manager_note = " Please note that only a manager can approve any refund, and a manager will review your request."
        if analysis is None:
            return fallback_analysis(text, booking)

        topics = list(dict.fromkeys(analysis.topics))
        if refund_kw and "refund" not in topics:
            topics.append("refund")
        escalate = bool(analysis.escalate) or ("refund" in topics) or ("safety" in topics)
        reply = analysis.reply_text
        if "refund" in topics and "manager" not in reply.lower():
            reply += manager_note

        repair_room = analysis.needs_repair_room
        if isinstance(repair_room, int):
            try:
                if booking and booking.get("room") is not None:
                    repair_room = int(booking["room"])
            except Exception:
                pass
        else:
            repair_room = None
        return {"reply": reply, "topics": topics, "escalate": escalate, "repair_room": repair_room}

    def reply_to(self, ev) -> Optional[bool]:
        data = ev.get("data", ev)
        mid = data["message_id"]
        bid = data.get("booking_id")
        text = data.get("text", "")

        if "_analysis" not in ev:
            booking = self.bookings.get(bid)
            if booking is None:
                self.refresh_bookings()
                booking = self.bookings.get(bid, {})
            prompt = f"""
You are a hotel front-desk assistant. Analyze this guest message and write a reply.
Booking info: {json.dumps(booking)}
Guest message: "{text}"

STRICT RULES:
1. escalate = True ONLY if the guest wants a refund / money back OR someone could get hurt
   (safety hazard). Otherwise False.
2. NEVER agree to give money back or promise a refund. Say a manager will review it.
3. Include EVERY topic that applies from: room_problem, noise, late_arrival, early_checkin,
   refund, lost_property, safety, question.
4. If something in their room is broken (not merely noisy), set needs_repair_room to their room
   number ({booking.get('room')}), otherwise null.
5. Keep the reply short, warm and specific to what they wrote.
"""
            analysis = ask_structured(FAST_MODEL, prompt, MessageAnalysis)
            if analysis is None:
                age = now_min() - ev.get("_seen_min", now_min())
                limit = 12 if is_urgent_text(text) else 80
                if age < limit:
                    ev["_retry_at"] = time.time() + 3
                    return None
                print(f"  [fallback] AI still unavailable after {age} hotel min -> rule-based reply")
            a = self.finalize_analysis(analysis, text, booking)
            ev["_analysis"] = a
            rr = a["repair_room"]
            if rr is not None and rr not in self.repair_queue:
                self.repair_queue.append(rr)

        a = ev["_analysis"]
        res = api_post("/reply", {
            "message_id": mid,
            "text": a["reply"],
            "topics": a["topics"],
            "escalate": a["escalate"],
        })
        return bool(res.get("_ok"))

    def process_messages(self, limit=2):
        items = sorted(self.msg_queue.values(),
                       key=lambda e: (0 if is_urgent_text(e.get("data", {}).get("text", "")) else 1,
                                      e.get("_order", 0)))
        handled = 0
        for ev in items:
            if handled >= limit:
                break
            if ev.get("_retry_at", 0) > time.time():
                continue
            mid = ev.get("data", ev)["message_id"]
            handled += 1
            try:
                ok = self.reply_to(ev)
            except Exception as e:
                print(f"  message error: {e}")
                ok = False
            if ok is None:
                continue
            if not ok:
                ev["_attempts"] = ev.get("_attempts", 0) + 1
            if ok or ev.get("_attempts", 0) >= 3:
                self.msg_queue.pop(mid, None)

    def handle_notice(self, text: str):
        print(f"\n====================\n[NOTICE RECEIVED] hotel_time={now_min() // 60:02d}:{now_min() % 60:02d}\n{text}\n====================\n")
        self.refresh_rooms()
        prompt = f"""
A hotel operational notice arrived during the shift:
"{text}"

Current hotel time (minutes since midnight): {now_min()}
Current rooms state: {json.dumps(self.rooms)}
Current bookings: {json.dumps(list(self.bookings.values()))}
Rooms already blocked: {json.dumps(list(self.blocked))}
Cleaners currently available: {self.max_cleaners}

Available POST endpoints:
- /assign (booking_id and room): assigns a room, or MOVES a guest who is already staying
- /clean (room)
- /repair (room)

Rules:
- Rooms ending in 1,2=single; 3,4=double; 5=family. Never downgrade a guest.
- step_free=true guests MUST be on floor 1.
- Never send a cleaner into an occupied room.
- 2 cleaners (30 min each) and 1 repair person (45 min each).
- Do not move guests unless the notice requires it. If you must move one, move to a free,
  clean, suitable room, and move as few guests as possible.
- Deal with the notice completely before its deadline.
- blocked_rooms: rooms that must not be given to any guest because of the notice.
- max_cleaners: only if the notice changes how many cleaners are available, else null.

Return the exact ordered sequence of API calls needed.
"""
        plan = ask_structured(SMART_MODEL, prompt, NoticeAction)
        if plan is None and ai_available():
            plan = ask_structured(FAST_MODEL, prompt, NoticeAction)
        if plan is None:
            raise RuntimeError("AI notice plan failed")
        print(f"  [AI Notice Plan] {plan.summary}")

        if plan.max_cleaners in (1, 2):
            self.max_cleaners = plan.max_cleaners
        repaired = {a.room for a in plan.actions if a.endpoint == "/repair"}
        for rn in plan.blocked_rooms:
            self.blocked[rn] = bool(plan.unblock_after_repair and rn in repaired)

        by_room = {r["room"]: r for r in self.rooms}
        for act in plan.actions:
            room = by_room.get(act.room)
            if act.endpoint == "/assign":
                if not act.booking_id:
                    continue
                b = self.bookings.get(act.booking_id)
                if room is None:
                    print(f"  [skip] unknown room {act.room}")
                    continue
                if b is not None and not (get_room_tier(act.room) >= required_tier(b.get("room_type"))
                                          and (not b.get("step_free") or room.get("floor") == 1)):
                    print(f"  [skip] unsuitable room {act.room} for {act.booking_id}")
                    continue
                occ = room.get("occupied_by")
                if occ is not None and occ != act.booking_id:
                    print(f"  [skip] room {act.room} is occupied by {occ}")
                    continue
                res = api_post("/assign", {"booking_id": act.booking_id, "room": act.room})
                if res.get("_ok"):
                    for r in self.rooms:
                        if r.get("occupied_by") == act.booking_id:
                            r["occupied_by"] = None
                    room["occupied_by"] = act.booking_id
                    if b is not None:
                        b["room"] = act.room
                    if act.booking_id in self.waiting:
                        self.waiting.remove(act.booking_id)
            elif act.endpoint == "/clean":
                if room is not None and room.get("occupied_by") is not None:
                    print(f"  [skip] refusing to clean occupied room {act.room}")
                    continue
                busy = {r["room"] for r in self.rooms if r.get("cleaner_inside")} | set(self.cleaning_sent)
                if len(busy) >= self.max_cleaners:
                    if act.room not in self.priority_clean:
                        self.priority_clean.append(act.room)
                    continue
                res = api_post("/clean", {"room": act.room})
                if res.get("_ok"):
                    self.cleaning_sent[act.room] = now_min()
            elif act.endpoint == "/repair":
                if self.repair_busy_since is None:
                    res = api_post("/repair", {"room": act.room})
                    if res.get("_ok"):
                        self.repair_busy_since = now_min()
                elif act.room not in self.repair_queue:
                    self.repair_queue.insert(0, act.room)

    def process_notices(self):
        for n in list(self.notice_queue):
            if not ai_available():
                if time.time() - n.get("_warned", 0) > 20:
                    n["_warned"] = time.time()
                    print(f"  !! NOTICE WAITING (AI down): {n['text']}\n  !! Handle BY HAND if credits are not fixed soon.")
                continue
            n["attempts"] += 1
            try:
                self.handle_notice(n["text"])
                self.notice_queue.remove(n)
            except Exception as e:
                print(f"  notice error: {e}  (attempt {n['attempts']}/5; if it keeps failing, handle it BY HAND)")
                if not ai_available():
                    n["attempts"] -= 1
                elif n["attempts"] >= 5:
                    print(f"  !! GIVING UP on notice, DO IT BY HAND: {n['text']}")
                    self.notice_queue.remove(n)

    def run(self):
        print(f"Starting Hotel Manager (models: {FAST_MODEL} / {SMART_MODEL})")
        check_ai_at_startup()
        self.refresh_bookings()
        loop = 0
        while True:
            try:
                loop += 1
                if loop % 6 == 0:
                    st = api_get("/status")
                    if st.get("finished") or str(st.get("status", "")).lower() in ("finished", "ended", "over"):
                        print("Hotel day has finished! Exiting.")
                        break

                resp = api_get(f"/events?after={self.after}")
                events = resp.get("events", [])
                self.refresh_rooms()

                for ev in events:
                    eid = ev.get("event_id")
                    if eid in self.seen_events:
                        continue
                    self.seen_events.add(eid)
                    try:
                        self.process_event(ev)
                    except Exception as e:
                        print(f"  event error: {e}")
                self.after = resp.get("next", self.after)

                steps = [self.assign_arrivals, self.dispatch_cleaners, self.dispatch_repair,
                         self.process_notices, self.process_messages]
                for step in steps:
                    try:
                        step()
                    except Exception as e:
                        print(f"  step {step.__name__} error: {e}")
                        traceback.print_exc()

                if len(events) < 50:
                    time.sleep(0.3)
            except KeyboardInterrupt:
                print("Stopped by user.")
                break
            except Exception as e:
                print(f"Loop error: {e}")
                time.sleep(0.5)

if __name__ == "__main__":
    Manager().run()