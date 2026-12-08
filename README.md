# Automated Hotel Operations Agent (`hotel_manager_2.py`)

An autonomous Python control agent built to manage simulated hotel operations across a full 16-hour shift (`06:00` to `22:00`) via REST API polling, deterministic constraint scheduling, and structured LLM reasoning.

---

## System Architecture & Control Loop

```text
+-------------------------------------------------------------------------+
|                        Hotel REST API (Legacy PMS)                      |
|  GET /status   GET /rooms   GET /bookings   GET /events?after=<cursor>  |
+------------------------------------+------------------------------------+
                                     |
                        0.22s Throttle + 5xx Retries
                                     v
+-------------------------------------------------------------------------+
|                       Event Ingestion & State Sync                      |
|  - Deduplicates events via seen_events                                  |
|  - Tracks bookings, waiting arrivals, dirty rooms, & active queues      |
+------------------------------------+------------------------------------+
                                     |
         +---------------------------+---------------------------+
         v                           v                           v
+-----------------+       +---------------------+       +-----------------+
| Arrival Engine  |       | Resource Schedulers |       | AI / Fallback   |
| - Hard rules:   |       | - Cleaners (max 2,  |       | - Guest msgs    |
|   tier, floor 1 |       |   30m, unoccupied)  |       | - Room comments |
|   & blocked     |       | - Repair (max 1,    |       | - Mid-day       |
| - Lowest tier & |       |   45m, FIFO queue)  |       |   notices       |
|   room # first  |       | - Priority sorting  |       | - Rule fallback |
+--------+--------+       +----------+----------+       +--------+--------+
         |                           |                           |
         +---------------------------+---------------------------+
                                     |
                                     v
      POST /assign     POST /clean     POST /repair     POST /reply
```

---

## Why Google Gemini API Was Chosen Over OpenAI API

During development and practice runs, the LLM integration was migrated from OpenAI/OpenRouter to the Google Gemini API (`https://generativelanguage.googleapis.com/v1beta/openai/`) while keeping the standard `openai` Python SDK client.

- **Token cost efficiency & free tier access:** A 60-minute hotel shift generates continuous guest messages, booking comments, and mid-day operational notices. Using Gemini Flash-Lite (`gemini-3.5-flash-lite` / `gemini-2.5-flash-lite`) for high-frequency tasks (guest message classification and comment-based room matching) and Gemini Flash (`gemini-3.5-flash` / `gemini-2.5-flash`) for complex multi-step mid-day notices significantly reduces per-token costs compared to OpenAI's GPT-4o models, while allowing development and testing on Google AI Studio's free tier.
- **OpenAI-compatible drop-in endpoint:** Google's OpenAI compatibility layer allows using `OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/")` directly with JSON-schema prompting and Pydantic (`model_validate_json`) validation, without rewriting the SDK client.
- **Resilient quota & rate-limit protection (`ai_available` + `fallback_analysis`):** Because free-tier LLM endpoints enforce strict requests-per-minute (RPM) and quota limits, `hotel_manager_2.py` includes circuit-breaker tracking (`AI_DEAD_UNTIL`) and a deterministic rule-based fallback (`fallback_analysis()`). If the Gemini API returns `429` (rate limit) or `401`/`402`/`403` (quota/key errors), the bot automatically classifies topics (`safety`, `refund`, `room_problem`, `noise`, `late_arrival`, `early_checkin`, `lost_property`, `question`), enforces refund escalation rules, and dispatches room repairs without dropping guest SLAs.

---

## Core Operational Logic & Hotel Rules

### 1. Room Assignment & Constraint Enforcement (`choose_room`, `suits`)

**Property layout:** 20 rooms across 4 floors (101–405). Last digits 1–2 = Single (Tier 1), 3–4 = Double (Tier 2), 5 = Family (Tier 3).

**Hard constraints (`suits()`):**

- Never assigns rooms in `self.blocked` (populated dynamically by operational notices).
- Enforces `get_room_tier(room) >= required_tier(room_type)` so guests are never downgraded.
- Enforces `floor == 1` whenever `step_free` is `True`.

**Selection strategy:** Candidate rooms are sorted by `(tier, room_number)` so exact-tier matches are assigned before upgrades. If a booking has no comment, the lowest matching room is assigned immediately without an LLM call; if a comment is present, Gemini selects the best matching room from the pre-filtered valid candidates.

### 2. Housekeeping & Maintenance Queues (`dispatch_cleaners`, `dispatch_repair`)

**Housekeeping (2 cleaners, 30 hotel minutes/room, 4-hour SLA):**

- Never dispatches a cleaner into an occupied room (`occupied_by is None`).
- Prioritizes rooms via a multi-key sort: notice-flagged priority rooms → rooms matching currently waiting arrivals → rooms approaching the 4-hour dirty limit (>= 150 min) → rooms matching upcoming arrivals → oldest dirty timestamp.

**Maintenance (1 repair person, 45 hotel minutes/job, 2-hour SLA):**

- Automatically queues room repairs when guest messages report broken fixtures/appliances, and dispatches sequentially via a FIFO queue (`self.repair_queue`).

### 3. Guest Messaging & Escalation Guardrails (`reply_to`, `finalize_analysis`)

- **Urgency prioritization:** Incoming messages are sorted so safety-critical keywords (fire, smoke, gas, hurt, spark, flood, leak, etc.) are answered before the 30-minute safety SLA, while standard messages are answered within 2 hours.
- **Strict escalation & refund policy:** Sets `escalate: true` only when a guest requests a refund/money back or when a safety hazard is present. Post-processing guardrails ensure the bot never promises a refund and always notes that only a manager can approve refunds.

### 4. Mid-Day Operational Notices (`handle_notice`)

- Parses plain-English operational disruptions into structured `NoticeAction` plans containing ordered `/assign` (guest relocations), `/clean`, and `/repair` calls, alongside `blocked_rooms` and `max_cleaners` state updates.
- Validates every AI-generated action against live room occupancy, room-tier rules, and `step_free` requirements before sending API requests.

### 5. Legacy API Resilience (`api_get`, `api_post`)

- Enforces a 0.22s minimum interval between HTTP calls (`_throttle()`) to stay safely below the 5 requests/second rate limit.
- Implements automatic retries with backoff for transient `500`–`504` server errors, and parses `hotel_time` from every response payload to track simulation time accurately.

---

## Project Structure

```text
azzurro-hotel-manager/
├── hotel_manager_2.py   # Main autonomous control loop, schedulers, & Gemini integration
├── requirements.txt     # Python dependencies (requests, openai, pydantic, python-dotenv)
├── .gitignore           # Excludes .env, virtual environments, and Python cache files
└── README.md            # Project architecture and documentation
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root (excluded from Git via `.gitignore`):

```env
HOTEL_API_KEY=your_hotel_api_key_here
GEMINI_API_KEY=your_google_ai_studio_api_key_here
FAST_MODEL=gemini-2.5-flash-lite
SMART_MODEL=gemini-2.5-flash
```

### 3. Run the Agent

1. Start a practice or final session on the Azzurro Hotels simulation dashboard.
2. Immediately launch the script locally:

```bash
python hotel_manager.py
```

---

## Post-Run Retrospective & Potential Improvements

During the final run, a mid-day notice at 13:47 reported a stuck fire door on Floor 3, requiring Floor 4 (401–405) to be evacuated by 16:47 and closed to new guests, reducing total hotel capacity by 25%. Shortly afterward (13:51), arriving guest Liam Ito waited 30 hotel minutes without a usable room and left at 14:21.

Key architectural improvements identified from this run:

1. **Strict tier preservation under comments:** Restrict `choose_room()` to exact-tier rooms first even when comments are present, preventing single bookings from consuming double/family rooms unless no exact-tier room exists.
2. **Notice-first loop ordering:** Execute `process_notices()` before `assign_arrivals()` and `dispatch_cleaners()` on every tick so room blocks and emergency guest relocations take immediate priority over routine assignments.
3. **Predictive room reservation:** Pre-match upcoming bookings (`GET /bookings`) to clean rooms ahead of arrival so housekeeping prioritizes exact upcoming tier needs.
