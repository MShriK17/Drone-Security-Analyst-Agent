```markdown
# 🛡️ Drone Security Analyst Agent

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://mshrik17-drone-security-analyst-agent-app-7nd3oo.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Tests-19%20Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white)](#testing)

An autonomous **Drone Security Analyst Agent** that fuses live aerial video frames with drone telemetry (`zone`, `lat/lon`, `altitude`, `battery`, `timestamp`) to log property activity, track cross-frame behavioral patterns over a 24-hour patrol, trigger real-time severity-graded alerts, and answer natural-language security questions.

🔗 **Live Deployed App:** [https://mshrik17-drone-security-analyst-agent-app-7nd3oo.streamlit.app/](https://mshrik17-drone-security-analyst-agent-app-7nd3oo.streamlit.app/)

---

## ✨ Key Features

* **Multimodal Telemetry & Visual Fusion:** Processes simulated text-frame streams and uploaded aerial images (via **Gemini Vision**) alongside strict Pydantic v2-validated drone telemetry.
* **Stateful 24-Hour Context Tracking:** Maintains cross-frame memory to detect repeat visits (e.g., *"Blue Ford F150 spotted 2 times today"*) and multi-frame intruder trajectories across zones (e.g., `main_gate -> east_perimeter -> south_driveway`).
* **Hybrid Deterministic + LLM Alert Engine:** Combines zero-latency deterministic rules (`REPEAT_VEHICLE_VISIT`, `AFTER_HOURS_PERSON`, `LOITERING_ESCALATION`, `LOW_BATTERY_RTD`) with LLM-enriched security advisories—producing **zero false positives** on normal daytime activity.
* **Graceful Offline Fallback:** Automatically runs in `Mode: Gemini Live` when `GEMINI_API_KEY` is configured and degrades cleanly to `Mode: Offline Deterministic Fallback` if offline or rate-limited.
* **Frame-by-Frame SQLite Index:** Query indexed frames by object keyword (e.g., `f150`, `person`), property zone, and cross-midnight ISO-8601 time ranges.
* **Executive Summary & Follow-Up Q&A:** Generates a 1-sentence patrol summary and answers grounded natural-language questions directly from indexed frames and alerts.
* **Interactive Security Ops Dashboard:** Dark-themed Streamlit UI featuring full patrol playback, frame-by-frame stepping, live custom frame injection, and image upload.

---

## 🏗️ System Architecture

```text
[Simulated Drone Stream / Custom Injection / Uploaded Image]
       (Video Frame + Telemetry: timestamp, zone, alt, battery)
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                1. INGESTION & VISION LAYER                      │
│  • Pydantic v2 Strict Validation (src/models.py)                │
│  • Text-Frame Parser / Gemini Vision VLM (src/analyzer.py)      │
└────────────────────────────────┬────────────────────────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
┌───────────────────────────┐         ┌───────────────────────────┐
│   2A. RULE ENGINE         │         │   2B. STATEFUL AGENT      │
│   (Deterministic Core)    │         │   (Cross-Frame Memory)    │
│ • After-hours zones       │         │ • Entity sighting history │
│ • Tampering indicators    │         │ • Multi-frame loitering   │
│ • Low battery (< 20%)     │         │   duration & zone path    │
└─────────────┬─────────────┘         └─────────────┬─────────────┘
              └──────────────────┬──────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                3. FRAME-BY-FRAME INDEX (SQLite)                 │
│  • `frames` table: indexed by timestamp, zone, objects          │
│  • `alerts` table: severity, rule_triggered, recommended_action │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│             4. STREAMLIT ANALYST DASHBOARD (app.py)             │
│  [Live Mission Feed] [Security Alerts] [Frame Index] [Q&A]      │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language & Validation** | Python 3.11+, Pydantic v2 |
| **VLM / LLM Engine** | Google Gemini (`google-genai` SDK) + Deterministic Fallback |
| **Database & Indexing** | SQLite3 (File-backed & `:memory:` for isolated tests) |
| **Frontend & Deployment** | Streamlit, Streamlit Community Cloud |
| **Testing** | Pytest (19 unit & end-to-end behavioral tests) |

---

## 📂 Project Structure

```text
├── .streamlit/
│   └── config.toml             # Dark security-ops theme configuration
├── data/
│   └── simulated_patrol.json   # 10-frame cross-midnight 24h patrol dataset
├── src/
│   ├── models.py               # Pydantic v2 schemas (Telemetry, IndexedFrame, SecurityAlert)
│   ├── database.py             # SQLiteFrameIndex (insert, query by object/zone/time)
│   ├── analyzer.py             # Text-frame parser & Gemini Vision image analyzer
│   ├── agent.py                # Stateful DroneSecurityAnalystAgent & hybrid alert rules
│   └── qa_engine.py            # 1-sentence executive summary & grounded Q&A engine
├── tests/
│   ├── test_foundation.py      # 10 tests: dataset loading, Pydantic validation, SQLite queries
│   └── test_agent.py           # 9 tests: alerts, zero false positives, trajectory, Q&A
├── app.py                      # Main Streamlit Analyst Dashboard
├── requirements.txt            # Python dependencies
└── .env.example                # Environment variable template
```

---

## 🚀 Local Setup & Usage

### 1. Clone the repository
```bash
git clone [https://github.com/MShriK17/drone-security-analyst-agent.git](https://github.com/MShriK17/drone-security-analyst-agent.git)
cd drone-security-analyst-agent
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables (Optional for Gemini Live Mode)
Copy `.env.example` to `.env` and add your Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```
> **Note:** The app works out-of-the-box without an API key in `Mode: Offline Deterministic Fallback`.

### 4. Run the Streamlit dashboard
```bash
streamlit run app.py
```

---

## 🧪 Testing

Run the full automated test suite (19 unit and end-to-end behavioral tests):
```bash
pytest -v
```

**Verified Test Coverage:**
* Strict Pydantic validation (out-of-range telemetry, extra fields, ISO-8601 timestamps)
* Case-insensitive object search and cross-midnight SQLite time-range queries
* Zero false-positive alerts on normal daytime frames (delivery van, stray dog, maintenance workers)
* `REPEAT_VEHICLE_VISIT` detection (`Blue Ford F150` at `08:30` and `12:00`)
* `AFTER_HOURS_PERSON` (`HIGH`) and multi-frame `LOITERING_ESCALATION` (`CRITICAL`)
* `LOW_BATTERY_RTD` (`MEDIUM`) telemetry safety alert at `< 20%` battery
* Single-sentence executive summary and grounded Q&A responses

---

## 📈 Production Scalability Roadmap

To scale from a single docked drone to a 50+ drone enterprise fleet:
1. **Edge Pre-Filtering:** Run lightweight object detection (e.g., YOLOv8n) on the drone dock to discard empty frames before invoking cloud VLMs.
2. **Event-Driven Streaming:** Ingest telemetry and keyframes via **Apache Kafka** or **Redis Streams** partitioned by `drone_id`.
3. **Production Storage:** Migrate SQLite to **PostgreSQL + `pgvector`** for hybrid SQL + semantic search and **TimescaleDB** for high-frequency telemetry.
4. **Distributed State:** Externalize cross-frame entity memory into **Redis** with TTL windows for stateless horizontal scaling.

---

## 👤 Author

**Mahesh Shridhar Khumkar**  
B.E. in Artificial Intelligence & Data Science  
* [Live Demo](https://mshrik17-drone-security-analyst-agent-app-7nd3oo.streamlit.app/)

```
