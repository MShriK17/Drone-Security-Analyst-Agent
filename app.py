"""Streamlit Analyst Dashboard for the Drone Security Analyst Agent."""

from __future__ import annotations

import html
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.agent import DroneSecurityAnalystAgent
from src.analyzer import analyze_image_frame, get_gemini_model
from src.database import SQLiteFrameIndex
from src.models import IndexedFrame, RawFrameInput, SecurityAlert, Telemetry
from src.qa_engine import answer_question, generate_patrol_summary

load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent
PATROL_DATASET_PATH = PROJECT_ROOT / "data" / "simulated_patrol.json"

SEVERITY_ORDER = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
SEVERITY_COLORS = {
    "CRITICAL": "#ef4444",
    "HIGH": "#f97316",
    "MEDIUM": "#eab308",
    "LOW": "#38bdf8",
}

st.set_page_config(
    page_title="Drone Security Analyst Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling (Dark Security-Ops Theme)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
      }
      .ops-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #1e293b;
      }
      .ops-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
      }
      .ops-subtitle {
        font-size: 0.88rem;
        color: #94a3b8;
        margin: 0.2rem 0 0 0;
      }
      .mode-badge {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
      }
      .mode-live {
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.35);
      }
      .mode-offline {
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(125, 211, 252, 0.3);
      }
      .exec-banner {
        background: linear-gradient(135deg, #131b2b 0%, #0f172a 100%);
        border: 1px solid #1e293b;
        border-left: 4px solid #22d3ee;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 1.1rem;
      }
      .exec-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #22d3ee;
        font-weight: 700;
        margin-bottom: 0.35rem;
      }
      .exec-text {
        font-size: 0.98rem;
        color: #f1f5f9;
        line-height: 1.48;
        margin: 0;
      }
      .alert-card {
        background: #131b2b;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
      }
      .alert-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
        margin-bottom: 0.45rem;
        font-size: 0.8rem;
        color: #94a3b8;
      }
      .sev-pill {
        display: inline-block;
        padding: 0.14rem 0.52rem;
        border-radius: 4px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        color: #0b0f17;
      }
      .alert-rule {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.78rem;
        color: #e2e8f0;
        background: #1e293b;
        padding: 0.12rem 0.45rem;
        border-radius: 4px;
      }
      .alert-msg {
        color: #f8fafc;
        font-size: 0.94rem;
        margin: 0 0 0.38rem 0;
        line-height: 1.4;
      }
      .alert-action {
        color: #cbd5e1;
        font-size: 0.84rem;
        margin: 0;
      }
      .frame-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.55rem;
      }
      .frame-head {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem;
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 0.3rem;
      }
      .frame-id {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        color: #22d3ee;
        font-weight: 600;
      }
      .frame-summary {
        color: #f1f5f9;
        font-size: 0.93rem;
        margin: 0 0 0.35rem 0;
      }
      .obj-tag {
        display: inline-block;
        font-size: 0.72rem;
        color: #cbd5e1;
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 999px;
        padding: 0.1rem 0.5rem;
        margin: 0.12rem 0.28rem 0.12rem 0;
      }
      [data-testid="stMetric"] {
        background: #131b2b;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.85rem 1rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers & Session Initialization
# ---------------------------------------------------------------------------
def _secrets_file_exists() -> bool:
    """Check standard Streamlit secrets.toml locations before touching st.secrets."""
    candidates = [
        PROJECT_ROOT / ".streamlit" / "secrets.toml",
        Path.home() / ".streamlit" / "secrets.toml",
    ]
    return any(path.is_file() for path in candidates)


def _resolve_gemini_api_key() -> str | None:
    """Resolve GEMINI_API_KEY from environment/.env first, then st.secrets."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    if not _secrets_file_exists():
        return None

    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return None

    if secret_key:
        os.environ["GEMINI_API_KEY"] = secret_key
        return secret_key

    return None


def _load_simulated_patrol() -> list[RawFrameInput]:
    raw_items = json.loads(PATROL_DATASET_PATH.read_text(encoding="utf-8"))
    return [RawFrameInput.model_validate(item) for item in raw_items]


def _init_session_state(gemini_live: bool) -> None:
    if "session_db_dir" not in st.session_state:
        tmp_dir = tempfile.TemporaryDirectory(prefix="drone_patrol_")
        st.session_state.session_db_dir = tmp_dir
        db_path = Path(tmp_dir.name) / "patrol.db"
        db = SQLiteFrameIndex(db_path)
        db.init_db()
        st.session_state.db = db
        st.session_state.agent = DroneSecurityAnalystAgent(db=db, use_llm=gemini_live)
        st.session_state.patrol_frames = _load_simulated_patrol()
        st.session_state.next_frame_idx = 0
        st.session_state.custom_counter = 1
        st.session_state.chat_history = []
        st.session_state.auto_ran = False
        st.session_state.cached_summary = None
        st.session_state.summary_frame_count = -1
        st.session_state.last_injection = None
    else:
        st.session_state.agent.use_llm = gemini_live


def _invalidate_summary() -> None:
    st.session_state.cached_summary = None
    st.session_state.summary_frame_count = -1


def _reset_patrol(gemini_live: bool) -> None:
    db: SQLiteFrameIndex = st.session_state.db
    db.clear_db()
    st.session_state.agent = DroneSecurityAnalystAgent(db=db, use_llm=gemini_live)
    st.session_state.next_frame_idx = 0
    st.session_state.custom_counter = 1
    st.session_state.chat_history = []
    st.session_state.auto_ran = True
    st.session_state.last_injection = None
    _invalidate_summary()


def _run_full_patrol(gemini_live: bool, *, show_progress: bool = True) -> None:
    _reset_patrol(gemini_live)
    frames: list[RawFrameInput] = st.session_state.patrol_frames
    agent: DroneSecurityAnalystAgent = st.session_state.agent

    progress = st.progress(0.0, text="Starting 24h patrol replay...") if show_progress else None
    for idx, raw_frame in enumerate(frames, start=1):
        agent.process_frame(raw_frame)
        st.session_state.next_frame_idx = idx
        if progress is not None:
            progress.progress(
                idx / len(frames),
                text=f"Processed {raw_frame.frame_id} ({raw_frame.telemetry.zone})",
            )
            time.sleep(0.05)

    if progress is not None:
        progress.empty()
    _invalidate_summary()


def _format_short_ts(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M")


def _get_summary(db: SQLiteFrameIndex, frame_count: int, gemini_live: bool) -> str:
    if (
        st.session_state.cached_summary is None
        or st.session_state.summary_frame_count != frame_count
    ):
        st.session_state.cached_summary = generate_patrol_summary(
            db, use_llm=gemini_live
        )
        st.session_state.summary_frame_count = frame_count
    return st.session_state.cached_summary


def _render_alert_card(alert: SecurityAlert) -> None:
    color = SEVERITY_COLORS.get(alert.severity, "#94a3b8")
    sev = html.escape(alert.severity)
    rule = html.escape(alert.rule_triggered)
    ts = html.escape(_format_short_ts(alert.timestamp))
    aid = html.escape(alert.alert_id)
    fid = html.escape(alert.frame_id)
    msg = html.escape(alert.message)
    action = html.escape(alert.recommended_action)

    st.markdown(
        f"""
        <div class="alert-card" style="border-left: 4px solid {color};">
          <div class="alert-meta">
            <span class="sev-pill" style="background: {color};">{sev}</span>
            <span class="alert-rule">{rule}</span>
            <span>{aid} · {fid} · {ts}</span>
          </div>
          <p class="alert-msg">{msg}</p>
          <p class="alert-action"><strong>Recommended action:</strong> {action}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_frame_card(frame: IndexedFrame) -> None:
    tags = (
        "".join(
            f'<span class="obj-tag">{html.escape(obj)}</span>'
            for obj in frame.objects_detected
        )
        if frame.objects_detected
        else '<span class="obj-tag">no objects</span>'
    )
    st.markdown(
        f"""
        <div class="frame-card">
          <div class="frame-head">
            <span><span class="frame-id">{html.escape(frame.frame_id)}</span> &nbsp;·&nbsp; {html.escape(_format_short_ts(frame.timestamp))} &nbsp;·&nbsp; <strong>{html.escape(frame.zone)}</strong></span>
            <span>Alt: {frame.altitude_m:.1f} m &nbsp;|&nbsp; Battery: {frame.battery_pct:.0f}%</span>
          </div>
          <p class="frame-summary">{html.escape(frame.activity_summary)}</p>
          <div>{tags}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _frames_to_rows(frames: list[IndexedFrame]) -> list[dict[str, object]]:
    return [
        {
            "Frame ID": f.frame_id,
            "Timestamp": _format_short_ts(f.timestamp),
            "Zone": f.zone,
            "Altitude (m)": f.altitude_m,
            "Battery (%)": f.battery_pct,
            "Objects Detected": ", ".join(f.objects_detected) if f.objects_detected else "—",
            "Activity Summary": f.activity_summary,
        }
        for f in frames
    ]


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
api_key = _resolve_gemini_api_key()
gemini_live = bool(api_key)
_init_session_state(gemini_live)

db: SQLiteFrameIndex = st.session_state.db
agent: DroneSecurityAnalystAgent = st.session_state.agent
patrol_frames: list[RawFrameInput] = st.session_state.patrol_frames

# Auto-run the 10-frame patrol once on first load if DB is empty.
if not st.session_state.auto_ran and not db.query_frames():
    _run_full_patrol(gemini_live, show_progress=False)
    st.session_state.auto_ran = True


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ Control Panel")
    if gemini_live:
        st.markdown(
            '<span class="mode-badge mode-live">Mode: Gemini Live</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Model: `{get_gemini_model()}`")
    else:
        st.markdown(
            '<span class="mode-badge mode-offline">'
            "Mode: Offline Deterministic Fallback</span>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Add `GEMINI_API_KEY` to `.env` or Streamlit secrets to enable "
            "Gemini Vision & LLM advisory enrichment."
        )

    st.divider()

    if st.button("▶ Run Full 24h Patrol", use_container_width=True, type="primary"):
        _run_full_patrol(gemini_live, show_progress=True)
        st.toast("Completed full 10-frame 24h patrol replay.")

    step_disabled = st.session_state.next_frame_idx >= len(patrol_frames)
    if st.button("⏭ Step Next Frame", use_container_width=True, disabled=step_disabled):
        next_raw = patrol_frames[st.session_state.next_frame_idx]
        indexed, triggered = agent.process_frame(next_raw)
        st.session_state.next_frame_idx += 1
        _invalidate_summary()
        st.toast(
            f"Indexed {indexed.frame_id} ({indexed.zone}) · {len(triggered)} alert(s)"
        )

    if st.button("↺ Reset Patrol", use_container_width=True):
        _reset_patrol(gemini_live)
        st.toast("Database cleared and agent state reset.")

    st.divider()
    stepped = st.session_state.next_frame_idx
    total_sim = len(patrol_frames)
    st.caption(f"Simulated patrol progress: **{stepped} / {total_sim}** frames")
    st.progress(stepped / total_sim if total_sim else 0.0)


# ---------------------------------------------------------------------------
# Header & Top KPI Strip
# ---------------------------------------------------------------------------
all_frames = db.query_frames()
all_alerts = db.get_all_alerts()
crit_high_count = sum(1 for a in all_alerts if a.severity in {"CRITICAL", "HIGH"})
latest_battery = all_frames[-1].battery_pct if all_frames else None

badge_html = (
    '<span class="mode-badge mode-live">Mode: Gemini Live</span>'
    if gemini_live
    else '<span class="mode-badge mode-offline">Mode: Offline Deterministic Fallback</span>'
)
st.markdown(
    f"""
    <div class="ops-header">
      <div>
        <h1 class="ops-title">🛡️ Drone Security Analyst Agent</h1>
        <p class="ops-subtitle">24/7 telemetry fusion · stateful repeat-visit &amp; loitering detection · indexed Q&amp;A</p>
      </div>
      <div>{badge_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Frames Indexed", len(all_frames))
kpi2.metric("Total Alerts", len(all_alerts))
kpi3.metric("Critical / High Alerts", crit_high_count)
if latest_battery is not None:
    bat_delta = "-Low battery RTD" if latest_battery < 20 else "Nominal"
    kpi4.metric(
        "Current Drone Battery (%)",
        f"{latest_battery:.0f}%",
        delta=bat_delta,
        delta_color="normal",
    )
else:
    kpi4.metric("Current Drone Battery (%)", "—")

st.markdown("")

# ---------------------------------------------------------------------------
# 4 Main Tabs
# ---------------------------------------------------------------------------
tab_feed, tab_alerts, tab_search, tab_qa = st.tabs(
    [
        "📡 Live Mission Feed",
        "🚨 Security Alerts",
        "🔍 Frame Index & Search",
        "💬 Ask the Analyst",
    ]
)

# --- Tab 1: Live Mission Feed ---
with tab_feed:
    with st.expander("➕ Test Live Frame / Custom Injection", expanded=False):
        inject_text_tab, inject_img_tab = st.tabs(
            ["Inject Simulated Text Frame", "Upload Image (Gemini Vision)"]
        )

        with inject_text_tab:
            with st.form("custom_frame_form", clear_on_submit=False):
                c1, c2, c3, c4 = st.columns(4)
                inj_zone = c1.selectbox(
                    "Zone",
                    [
                        "main_gate",
                        "garage",
                        "east_perimeter",
                        "west_perimeter",
                        "north_lawn",
                        "south_driveway",
                        "dock",
                    ],
                )
                inj_ts = c2.text_input(
                    "Timestamp (ISO-8601)",
                    value="2026-12-24T00:15:00",
                )
                inj_alt = c3.number_input("Altitude (m)", min_value=0.0, value=12.0, step=0.5)
                inj_bat = c4.number_input(
                    "Battery (%)", min_value=0.0, max_value=100.0, value=16.0, step=1.0
                )
                inj_desc = st.text_area(
                    "Frame Description",
                    value="Person in a dark hoodie loitering near the main gate latch with a flashlight.",
                    height=80,
                )
                submitted = st.form_submit_button("Process Custom Frame", type="primary")

            if submitted:
                try:
                    frame_id = f"CUST-{st.session_state.custom_counter:03d}"
                    raw_custom = RawFrameInput(
                        frame_id=frame_id,
                        timestamp=inj_ts.strip(),
                        telemetry=Telemetry(
                            zone=inj_zone,
                            lat=37.7750,
                            lon=-122.4193,
                            altitude_m=float(inj_alt),
                            battery_pct=float(inj_bat),
                        ),
                        frame_description=inj_desc.strip(),
                    )
                    indexed_custom, custom_alerts = agent.process_frame(raw_custom)
                    st.session_state.custom_counter += 1
                    st.session_state.last_injection = (indexed_custom, custom_alerts)
                    _invalidate_summary()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not process custom frame: {exc}")

            if st.session_state.last_injection is not None:
                last_frame, last_alerts = st.session_state.last_injection
                st.success(
                    f"Indexed {last_frame.frame_id}: {last_frame.activity_summary}"
                )
                if last_alerts:
                    for alert in last_alerts:
                        _render_alert_card(alert)
                else:
                    st.info("No security or safety alerts triggered by this frame.")

        with inject_img_tab:
            if not gemini_live:
                st.info(
                    "Gemini Vision image analysis requires `GEMINI_API_KEY`. "
                    "Add it to `.env` or Streamlit secrets (`st.secrets`) and reload "
                    "to analyze uploaded `.jpg` / `.png` frames."
                )
            uploaded = st.file_uploader(
                "Upload aerial or security frame (.jpg / .png)",
                type=["jpg", "jpeg", "png"],
            )
            ic1, ic2, ic3 = st.columns(3)
            img_zone = ic1.selectbox(
                "Image Zone",
                [
                    "main_gate",
                    "garage",
                    "east_perimeter",
                    "west_perimeter",
                    "north_lawn",
                    "south_driveway",
                    "dock",
                ],
                key="img_zone",
            )
            img_alt = ic2.number_input(
                "Image Altitude (m)", min_value=0.0, value=14.0, step=0.5, key="img_alt"
            )
            img_bat = ic3.number_input(
                "Image Battery (%)",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=1.0,
                key="img_bat",
            )
            if st.button("Analyze Image with Gemini Vision", disabled=uploaded is None):
                if not gemini_live:
                    st.warning(
                        "Cannot call Gemini Vision: `GEMINI_API_KEY` is not configured."
                    )
                elif uploaded is not None:
                    try:
                        img_frame_id = f"IMG-{st.session_state.custom_counter:03d}"
                        img_ts = datetime.now().replace(microsecond=0).isoformat()
                        img_telemetry = Telemetry(
                            zone=img_zone,
                            lat=37.7750,
                            lon=-122.4193,
                            altitude_m=float(img_alt),
                            battery_pct=float(img_bat),
                        )
                        with st.spinner("Analyzing frame with Gemini Vision..."):
                            analyzed = analyze_image_frame(
                                image_bytes=uploaded.getvalue(),
                                telemetry=img_telemetry,
                                timestamp=img_ts,
                                frame_id=img_frame_id,
                            )
                        db.insert_frame(analyzed)
                        st.session_state.custom_counter += 1
                        _invalidate_summary()
                        st.success(f"Analyzed and indexed {analyzed.frame_id}.")
                        _render_frame_card(analyzed)
                    except Exception as exc:
                        st.error(f"Gemini Vision analysis failed: {exc}")

    all_frames = db.query_frames()
    if not all_frames:
        st.info(
            "No frames indexed yet. Click **Run Full 24h Patrol** or **Step Next Frame** "
            "in the sidebar to begin."
        )
    else:
        view_mode = st.radio(
            "Feed layout",
            ["Cards", "Table"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if view_mode == "Table":
            st.dataframe(
                _frames_to_rows(all_frames),
                use_container_width=True,
                hide_index=True,
            )
        else:
            for frame in all_frames:
                _render_frame_card(frame)


# --- Tab 2: Security Alerts ---
with tab_alerts:
    all_alerts = db.get_all_alerts()
    selected_severities = st.multiselect(
        "Filter by severity",
        options=SEVERITY_ORDER,
        default=SEVERITY_ORDER,
    )
    filtered_alerts = [a for a in all_alerts if a.severity in selected_severities]

    st.caption(f"Showing **{len(filtered_alerts)}** of **{len(all_alerts)}** alert(s)")
    if not all_alerts:
        st.info("No security or safety alerts have been triggered yet.")
    elif not filtered_alerts:
        st.warning("No alerts match the selected severity filters.")
    else:
        for alert in filtered_alerts:
            _render_alert_card(alert)


# --- Tab 3: Frame Index & Search ---
with tab_search:
    all_frames = db.query_frames()
    available_zones = sorted({f.zone for f in all_frames})

    fcol1, fcol2, fcol3, fcol4 = st.columns([2, 1.3, 1.5, 1.5])
    kw_input = fcol1.text_input(
        "Object / keyword",
        placeholder="e.g., f150, truck, person, flashlight",
    )
    zone_choice = fcol2.selectbox(
        "Zone",
        options=["All zones", *available_zones],
    )
    start_input = fcol3.text_input(
        "Start time (ISO-8601)",
        value="",
        placeholder="2026-12-23T08:00:00",
    )
    end_input = fcol4.text_input(
        "End time (ISO-8601)",
        value="",
        placeholder="2026-12-24T00:15:00",
    )

    matches = db.query_frames(
        object_keyword=kw_input.strip() or None,
        zone=None if zone_choice == "All zones" else zone_choice,
        start_time=start_input.strip() or None,
        end_time=end_input.strip() or None,
    )

    st.caption(f"Found **{len(matches)}** matching frame(s)")
    if matches:
        st.dataframe(
            _frames_to_rows(matches),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No indexed frames match the current search filters.")


# --- Tab 4: Ask the Analyst ---
with tab_qa:
    summary_text = _get_summary(db, len(all_frames), gemini_live)
    st.markdown(
        f"""
        <div class="exec-banner">
          <div class="exec-label">1-Sentence Executive Summary</div>
          <p class="exec-text">{html.escape(summary_text)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("Quick sample questions:")
    sample_questions = [
        "What objects were in the video?",
        "How many times did the blue Ford F150 enter today?",
        "What suspicious activity happened around midnight?",
    ]
    qcols = st.columns(3)
    queued_question: str | None = None
    for idx, sq in enumerate(sample_questions):
        if qcols[idx].button(sq, key=f"sample_q_{idx}", use_container_width=True):
            queued_question = sq

    st.divider()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    typed_question = st.chat_input(
        "Ask about vehicles, zones, midnight incidents, or battery status..."
    )
    active_question = queued_question or typed_question

    if active_question:
        st.session_state.chat_history.append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing indexed patrol logs..."):
                reply = answer_question(active_question, db, use_llm=gemini_live)
            st.markdown(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
