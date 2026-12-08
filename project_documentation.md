# Azzurro Hotels — Autonomous Hotel Operations Manager

An autonomous, event-driven Python control system designed to manage a simulated 20-room, 4-floor hotel across a complete operating shift (`06:00` to `22:00`). The system integrates with a legacy-style RESTful Property Management System (PMS) API, combining deterministic operational guardrails with structured LLM reasoning via the **Google Gemini API** to handle guest check-ins, room preferences, housekeeping schedules, maintenance dispatches, guest support triage, and unexpected mid-day operational emergencies.

---

## System Architecture & Execution Loop

The core orchestrator (`Manager` in `hotel_manager_2.py`) runs locally as a continuous, fault-tolerant state machine that synchronizes its internal world model with the remote hotel simulation server.

```
┌──────────────────────────────────────────────────────────────────────┐
│                        Main Control Loop (run)                       │
├──────────────────────────────────────────────────────────────────────┤
│  1. Poll Status & Events   ──► GET /status, GET /events?after=cursor │
│  2. Sync Room State        ──► GET /rooms (occupancy, clean flags)   │
│  3. Deduplicate & Ingest   ──► process_event() -> update local state │
│  4. Execute Action Steps:                                            │
│     ├─► assign_arrivals()    ──► Filter & AI room pick -> POST /assign│
│     ├─► dispatch_cleaners()  ──► Priority queue (max 2) -> POST /clean│
│     ├─► dispatch_repair()    ──► FIFO queue (max 1)   -> POST /repair│
│     ├─► process_notices()    ──► Gemini SMART_MODEL   -> Multi-step  │
│     └─► process_messages()   ──► Safety-first triage  -> POST /reply │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Why Google Gemini API Instead of OpenAI?

During early prototyping, OpenAI and third-party aggregators were evaluated, but the final production script migrated to the **Google Gemini API** (`gemini-3.5-flash-lite` and `gemini-3.5-flash`) for four specific engineering and economic reasons:

1. **Token Cost Efficiency & Free-Tier Headroom:**
   A full 60-minute hotel shift generates dozens of guest messages, booking comments, and operational events. Paid OpenAI models incur higher per-token costs for continuous polling/triage loops, whereas Google AI Studio provides generous free-tier quotas and ultra-low token pricing on Flash/Flash-Lite models—eliminating the risk of hitting billing walls (`402 Payment Required`) mid-simulation.
2. **Tiered Model Routing (`FAST_MODEL` vs. `SMART_MODEL`):**
   * **`gemini-3.5-flash-lite` (`FAST_MODEL`):** Handles high-frequency, bounded classification tasks such as guest message triage (`MessageAnalysis`) and room comment matching (`RoomSelection`) with minimal latency.
   * **`gemini-3.5-flash` (`SMART_MODEL`):** Reserved exclusively for complex, multi-step spatial reasoning when parsing plain-English mid-day operational notices (`NoticeAction`), with an automatic fallback to `FAST_MODEL` if needed.
3. **Zero-Friction OpenAI SDK Compatibility:**
   By configuring the standard `openai` Python client with `base_url="https://generativelanguage.googleapis.com/v1beta/openai/"`, the codebase retains clean Pydantic schema enforcement (`response_format={"type": "json_object"}` + `model_validate_json`) without introducing additional vendor-specific SDK dependencies.
4. **Circuit Breaker & Deterministic Fallback (`_mark_ai_dead` & `fallback_analysis`):**
   Because free/low-cost LLM endpoints can enforce strict requests-per-minute (`429`) limits, the client implements a timed circuit breaker (`AI_DEAD_UNTIL`). If Gemini becomes temporarily rate-limited or unreachable, the manager automatically switches to a deterministic regex/keyword triage engine (`fallback_analysis`) so urgent safety escalations and guest replies are never delayed past their SLA deadlines.

---

## Core Operational Logic & Hard Guardrails

To prevent LLM hallucinations from violating strict hotel policies, every AI output passes through deterministic validation layers before any mutating `POST` request is sent.

### 1. Room Inventory & Constraint Satisfaction (`choose_room`, `suits`)
The hotel consists of **20 rooms across 4 floors** (`101`–`105` through `401`–`405`), where the final digit determines capacity:
* **Single (`Tier 1`):** Rooms ending in `1` or `2`
* **Double (`Tier 2`):** Rooms ending in `3` or `4`
* **Family (`Tier 3`):** Rooms ending in `5`

**Assignment Pipeline:**
1. **Hard Filtering (`suits`):** Eliminates any room that is currently occupied (`occupied_by != None`), dirty (`clean == False`), actively being cleaned (`cleaner_inside == True`), blocked by an operational notice (`room in self.blocked`), smaller than the booked `room_type`, or above **Floor 1** if `step_free` is `True`.
2. **Deterministic Sorting:** Candidate rooms are sorted by `(get_room_tier(room), room_number)` so the smallest sufficient tier and lowest room number are prioritized.
3. **Token-Saving Short-Circuit:** If a booking has no `comment`, the system bypasses the LLM entirely and assigns `cands[0]` immediately—cutting API latency and token consumption by ~60%.
4. **AI Preference Matching:** When a guest leaves a `comment` (e.g., requesting a quiet room, high floor, or extra space), Gemini selects from the pre-filtered `cands` list, and the code verifies `sel.chosen_room in cands` before calling `POST /assign`.

### 2. Housekeeping & Maintenance Scheduling (`dispatch_cleaners`, `dispatch_repair`)
* **Housekeeping (Max 2 Concurrent Cleaners, 30 Hotel Minutes/Room):**
  * Tracks `dirty_since` timestamps upon checkout to ensure every dirty room is cleaned well within the **4-hour SLA**.
  * Ranks dirty rooms using a multi-factor priority tuple:
    1. Notice-mandated priority rooms (`priority_clean`)
    2. Rooms matching currently waiting guests (`waiting_suit`)
    3. Rooms approaching the 4-hour overdue threshold (`>= 150` hotel minutes dirty)
    4. Rooms matching the earliest upcoming arrivals (`upcoming()`)
  * Explicitly blocks `POST /clean` if `occupied_by` is not `None`.
* **Maintenance (1 Repair Person, 45 Hotel Minutes/Job):**
  * Automatically queues room numbers extracted from guest messages (`needs_repair_room`) or operational notices into a FIFO `repair_queue`, tracking active repair timers (`repair_busy_since`) and clearing blocked flags (`unblock_after_repair`) upon `repair.finished` events.

### 3. Guest Message Triage & Escalation Guardrails (`reply_to`, `finalize_analysis`)
* **Urgency Prioritization:** `process_messages()` scans incoming texts against `URGENT_WORDS` (fire, smoke, gas, injury, leaks, electrical hazards) to process safety-critical messages ahead of routine questions, meeting the **30-minute safety SLA** vs. the **2-hour standard SLA**.
* **Multi-Topic Tagging:** Classifies messages across all applicable labels: `room_problem`, `noise`, `late_arrival`, `early_checkin`, `refund`, `lost_property`, `safety`, and `question`.
* **Strict Refund & Safety Policy Enforcement:** Regardless of LLM output, `finalize_analysis()` enforces two non-negotiable business rules:
  * `escalate` is forced to `True` **only** when `refund` or `safety` applies (and `False` otherwise).
  * If a refund is requested, a mandatory disclaimer (*"only a manager can approve any refund, and a manager will review your request"*) is appended if not already present so the bot never authorizes unauthorized payouts.

### 4. Mid-Day Operational Notices (`handle_notice`)
When an unexpected plain-English `notice` event arrives mid-shift (e.g., floor closures, broken fire doors, or emergency room preparations with a hard deadline), `handle_notice()` feeds the live room matrix, active bookings, and hotel rules into `SMART_MODEL` (`NoticeAction` schema) to:
1. Immediately populate `self.blocked` so new arrivals are not routed into restricted rooms/floors.
2. Generate validated `POST /assign` calls to relocate displaced guests to free, clean, tier-compliant rooms on unaffected floors.
3. Dispatch or prioritize `POST /clean` and `POST /repair` tasks required to satisfy the notice before its deadline.

---

## API Integration & Resilience Layer

| Endpoint | Method | Purpose & Handling Strategy |
| :--- | :--- | :--- |
| `/status` | `GET` | Polled every 6 loop iterations to detect shift completion cleanly. |
| `/events?after=N` | `GET` | Cursor-based event stream ingestion with `seen_events` deduplication and `hotel_time` clock synchronization. |
| `/rooms` | `GET` | Real-time ground truth for occupancy, cleanliness, and cleaner presence. |
| `/bookings` | `GET` | Hydrates full booking metadata (`room_type`, `step_free`, `comment`, `arrival_time`) on startup and on cache misses. |
| `/assign` | `POST` | Assigns arriving guests or relocates staying guests; updates local room state optimistically on HTTP 200. |
| `/clean` | `POST` | Dispatches a cleaner to an unoccupied dirty room (`max_cleaners` cap enforced). |
| `/repair` | `POST` | Dispatches the repair technician to a damaged room (single-worker lock enforced). |
| `/reply` | `POST` | Sends a single idempotent response per `message_id` with validated `topics` and `escalate` boolean. |

**Resilience Features:**
* **Rate-Limit Throttling (`_throttle`):** Enforces a `0.22s` minimum gap between requests (`~4.5 req/sec`) to stay safely below the API's `5 requests/second` ceiling.
* **Transient Error Recovery:** Retries HTTP `500`, `502`, `503`, and `504` responses with linear backoff (`0.4s * attempt`).

---

## Project Structure

```text
├── hotel_manager_2.py   # Main control loop, PMS API client, Gemini orchestration & fallbacks
├── requirements.txt     # Python dependencies (requests, openai, pydantic, python-dotenv)
├── .gitignore           # Excludes .env secrets, virtual environments, and __pycache__
└── README.md            # System architecture, design rationale, and setup guide
```

---

## Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory (ignored by Git via `.gitignore`):
```env
HOTEL_API_KEY=your_hotel_api_key_here
GEMINI_API_KEY=your_google_ai_studio_key_here

# Optional model overrides
FAST_MODEL=gemini-3.5-flash-lite
SMART_MODEL=gemini-3.5-flash
```

### 3. Run the Simulation
1. Click **Start a practice day** or **Start the final run** on the Azzurro Hotels simulation dashboard.
2. Immediately start the local controller:
   ```bash
   python hotel_manager_2.py
   ```
3. On startup, `check_ai_at_startup()` verifies Gemini connectivity before entering the live event loop until `hotel_time` reaches `22:00`.

---

## Engineering Retrospective & Future Improvements

Based on live simulation runs, two key architectural improvements were identified for future iterations:
1. **Strict Tier Preservation Under Capacity Shocks:** When a mid-day notice closes an entire floor (e.g., Floor 4 fire door blockage, removing 25% of total room inventory), relocating existing guests while handling incoming arrivals creates intense capacity contention on Floors 1–3. Enforcing strict exact-tier matching (preventing `single` bookings from being upgraded into `double` or `family` rooms to satisfy soft comments unless zero single rooms exist) prevents early upgrades from starving later double/family arrivals.
2. **Notice-First Loop Ordering & Proactive Room Reservation:** Executing `process_notices()` ahead of `assign_arrivals()` in every tick guarantees newly blocked floors are excluded before any incoming guest is assigned, while pre-allocating rooms for upcoming `bookings` allows housekeeping to prioritize cleaning the exact room tiers needed next.