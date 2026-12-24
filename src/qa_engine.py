"""Executive patrol summary and grounded natural-language Q&A engine."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime

from src.analyzer import call_gemini_text
from src.database import SQLiteFrameIndex
from src.models import IndexedFrame, SecurityAlert

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "happened",
    "how",
    "in",
    "is",
    "many",
    "of",
    "on",
    "or",
    "the",
    "there",
    "times",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "video",
    "patrol",
    "enter",
    "entered",
    "seen",
    "spotted",
    "today",
    "day",
    "time",
    "activity",
    "suspicious",
    "around",
}


def _format_hhmm(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%H:%M")


def _build_context_payload(
    frames: list[IndexedFrame], alerts: list[SecurityAlert]
) -> str:
    payload = {
        "frames": [frame.model_dump() for frame in frames],
        "alerts": [alert.model_dump() for alert in alerts],
    }
    return json.dumps(payload, indent=2)


def _collapse_to_single_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    # Keep up to the first sentence-ending punctuation if model emitted multiple.
    match = re.match(r"^([^.!?]+[.!?])", cleaned)
    sentence = match.group(1).strip() if match else cleaned
    if sentence and sentence[-1] not in ".!?":
        sentence += "."
    return sentence


def generate_patrol_summary(
    db: SQLiteFrameIndex, *, use_llm: bool = True
) -> str:
    """Return a concise one-sentence executive summary of the entire patrol."""
    frames = db.query_frames()
    alerts = db.get_all_alerts()

    if not frames:
        return "No patrol frames have been indexed yet."

    if use_llm:
        prompt = (
            "You are a security operations analyst. Write EXACTLY ONE concise "
            "executive summary sentence covering normal daytime activity, repeat "
            "vehicle visits, critical security incidents, and any drone battery "
            "safety event grounded ONLY in the JSON data below.\n\n"
            f"{_build_context_payload(frames, alerts)}"
        )
        llm_summary = call_gemini_text(prompt, temperature=0.2)
        if llm_summary:
            return _collapse_to_single_sentence(llm_summary)

    # Deterministic single-sentence summary fallback.
    clauses: list[str] = []

    normal_items = [
        obj
        for frame in frames
        for obj in frame.objects_detected
        if obj in {"delivery van", "stray dog", "maintenance workers"}
    ]
    unique_normal = list(dict.fromkeys(normal_items))
    if unique_normal:
        clauses.append(
            f"routine daytime activity ({', '.join(unique_normal)})"
        )

    repeat_alerts = [a for a in alerts if a.rule_triggered == "REPEAT_VEHICLE_VISIT"]
    if repeat_alerts:
        clauses.append(
            f"a repeat vehicle alert ({repeat_alerts[-1].message.rstrip('.')})"
        )

    critical_alerts = [a for a in alerts if a.severity == "CRITICAL"]
    high_alerts = [a for a in alerts if a.severity == "HIGH"]
    if critical_alerts:
        zones = list(
            dict.fromkeys(
                f.zone
                for f in frames
                if f.frame_id in {a.frame_id for a in critical_alerts}
            )
        )
        clauses.append(
            f"a critical after-hours loitering/escalation incident at "
            f"{', '.join(zones)}"
        )
    elif high_alerts:
        clauses.append(f"{len(high_alerts)} high-severity after-hours alert(s)")

    battery_alerts = [a for a in alerts if a.rule_triggered == "LOW_BATTERY_RTD"]
    if battery_alerts:
        min_bat = min(f.battery_pct for f in frames)
        clauses.append(f"a low-battery return to dock at {min_bat:.0f}%")

    if not clauses:
        return (
            f"Across {len(frames)} indexed frames, the patrol completed with no "
            "security or safety alerts."
        )

    if len(clauses) == 1:
        body = clauses[0]
    else:
        body = f"{', '.join(clauses[:-1])}, and {clauses[-1]}"

    return (
        f"Across {len(frames)} indexed frames with {len(alerts)} alert(s), "
        f"the patrol observed {body}."
    )


def answer_question(
    question: str, db: SQLiteFrameIndex, *, use_llm: bool = True
) -> str:
    """Answer natural-language follow-up questions grounded in SQLite patrol data."""
    frames = db.query_frames()
    alerts = db.get_all_alerts()

    if not frames:
        return "No patrol frames are indexed yet, so there is no activity to report."

    q_clean = question.strip()
    if not q_clean:
        return "Please enter a question about the indexed patrol frames or alerts."

    if use_llm:
        prompt = (
            "You are a drone security analyst answering a follow-up question. "
            "Answer concisely and accurately using ONLY the indexed frames and "
            "alerts below. Cite exact frame IDs, times, zones, and counts when "
            "relevant. If something is not present in the logs, say so clearly.\n\n"
            f"Question: {q_clean}\n\n"
            f"Patrol Logs:\n{_build_context_payload(frames, alerts)}"
        )
        llm_answer = call_gemini_text(prompt, temperature=0.1)
        if llm_answer:
            return llm_answer

    q_lower = q_clean.lower()

    # 1. General object inventory query.
    if any(phrase in q_lower for phrase in ("what objects", "list objects", "objects in", "objects were")):
        counts: Counter[str] = Counter()
        for frame in frames:
            for obj in frame.objects_detected:
                counts[obj] += 1
        if not counts:
            return "No objects were detected across the indexed patrol frames."
        items = ", ".join(
            f"{obj} ({cnt}x)" if cnt > 1 else obj for obj, cnt in counts.most_common()
        )
        return (
            f"Objects detected across {len(frames)} indexed frames: {items}."
        )

    # 2. Midnight / after-hours / incident queries.
    if any(
        term in q_lower
        for term in ("midnight", "after hours", "after-hours", "night", "intruder", "loiter", "incident")
    ):
        night_frames = [
            f
            for f in frames
            if (dt := datetime.fromisoformat(f.timestamp)).hour >= 22 or dt.hour < 5
        ]
        if not night_frames:
            return "No after-hours frames were recorded between 22:00 and 05:00."
        lines = [
            f"- {f.frame_id} ({_format_hhmm(f.timestamp)}, {f.zone}): {f.activity_summary}"
            for f in night_frames
        ]
        night_ids = {f.frame_id for f in night_frames}
        night_alerts = [a for a in alerts if a.frame_id in night_ids]
        if night_alerts:
            alert_lines = [
                f"- [{a.severity}] {a.rule_triggered} ({a.frame_id}): {a.message}"
                for a in night_alerts
            ]
            return (
                "After-hours activity:\n"
                + "\n".join(lines)
                + "\nTriggered alerts:\n"
                + "\n".join(alert_lines)
            )
        return "After-hours activity:\n" + "\n".join(lines)

    # 3. Battery / dock safety queries.
    if any(term in q_lower for term in ("battery", "dock", "low battery", "rtd", "charge")):
        lowest = min(frames, key=lambda f: f.battery_pct)
        bat_alerts = [a for a in alerts if a.rule_triggered == "LOW_BATTERY_RTD"]
        response = (
            f"Lowest recorded battery was {lowest.battery_pct:.0f}% at "
            f"{_format_hhmm(lowest.timestamp)} in {lowest.zone} ({lowest.frame_id})."
        )
        if bat_alerts:
            response += f" Alert: {bat_alerts[-1].message}"
        return response

    # 4. Direct substring match for multi-word vehicle phrases (e.g., "blue ford f150").
    q_tokens = [
        tok for tok in re.findall(r"[a-z0-9_]+", q_lower) if tok not in _STOPWORDS
    ]
    matched_frames: list[IndexedFrame] = []
    if q_tokens:
        for frame in frames:
            haystack = " ".join(
                [
                    frame.zone,
                    " ".join(frame.objects_detected),
                    frame.activity_summary,
                    frame.raw_description,
                ]
            ).lower()
            if all(tok in haystack for tok in q_tokens):
                matched_frames.append(frame)

        # Relax to any-token match ordered by match count if strict AND matched nothing.
        if not matched_frames:
            scored: list[tuple[int, IndexedFrame]] = []
            for frame in frames:
                haystack = " ".join(
                    [
                        frame.zone,
                        " ".join(frame.objects_detected),
                        frame.activity_summary,
                        frame.raw_description,
                    ]
                ).lower()
                score = sum(1 for tok in q_tokens if tok in haystack)
                if score > 0:
                    scored.append((score, frame))
            scored.sort(key=lambda pair: (-pair[0], pair[1].timestamp))
            matched_frames = [f for _, f in scored]

    if matched_frames:
        lines = [
            f"- {f.frame_id} ({_format_hhmm(f.timestamp)}, {f.zone}): {f.activity_summary}"
            for f in matched_frames
        ]
        count_word = "time" if len(matched_frames) == 1 else "times"
        header = (
            f"Found {len(matched_frames)} matching frame(s) (spotted "
            f"{len(matched_frames)} {count_word}):"
        )
        matched_ids = {f.frame_id for f in matched_frames}
        related_alerts = [a for a in alerts if a.frame_id in matched_ids]
        if related_alerts:
            alert_summary = "\n".join(
                f"- [{a.severity}] {a.rule_triggered}: {a.message}"
                for a in related_alerts
            )
            return f"{header}\n" + "\n".join(lines) + f"\nRelated alerts:\n{alert_summary}"
        return f"{header}\n" + "\n".join(lines)

    return (
        f"No indexed frames matched '{q_clean}' across {len(frames)} patrol frames."
    )
