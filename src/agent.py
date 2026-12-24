"""Stateful Drone Security Analyst Agent with deterministic + hybrid alerts."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from typing import Any

from src.analyzer import analyze_text_frame, call_gemini_text
from src.database import SQLiteFrameIndex
from src.models import IndexedFrame, RawFrameInput, SecurityAlert

_SPECIFIC_VEHICLE_PATTERN = re.compile(
    r"\b(?:ford|toyota|honda|chevy|chevrolet|nissan|dodge|ram|jeep|tesla|bmw|mercedes|"
    r"f-?150|camry|civic|silverado)\b",
    re.IGNORECASE,
)

_LOITERING_KEYWORDS = (
    "loitering",
    "latch",
    "flashlight",
    "looking over",
    "testing",
    "tamper",
)


def _format_hhmm(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%H:%M")


def _is_after_hours(timestamp: str) -> bool:
    dt = datetime.fromisoformat(timestamp)
    return dt.hour >= 22 or dt.hour < 5 or (dt.hour == 5 and dt.minute == 0 and dt.second == 0)


def _is_sensitive_zone(zone: str) -> bool:
    zone_lower = zone.lower()
    return zone_lower == "main_gate" or "perimeter" in zone_lower


def _extract_specific_vehicles(objects_detected: list[str]) -> list[str]:
    """Return specific identifiable vehicles (e.g., 'blue ford f150')."""
    vehicles: list[str] = []
    for obj in objects_detected:
        if _SPECIFIC_VEHICLE_PATTERN.search(obj):
            vehicles.append(obj.lower())
    return vehicles


class DroneSecurityAnalystAgent:
    """Maintains 24-hour patrol state, indexes frames, and emits hybrid alerts."""

    def __init__(self, db: SQLiteFrameIndex, use_llm: bool = False) -> None:
        self.db = db
        self.use_llm = use_llm
        self.db.init_db()
        self.entity_history: dict[str, list[dict[str, str]]] = {}
        self.recent_person_events: list[dict[str, str]] = []
        self._alert_counter = 0

    def _next_alert_id(self) -> str:
        self._alert_counter += 1
        return f"ALT-{self._alert_counter:03d}"

    def _enrich_recommendation(
        self, alert: SecurityAlert, frame: IndexedFrame
    ) -> str:
        """Optionally enrich recommended_action via Gemini, with safe fallback."""
        if not self.use_llm:
            return alert.recommended_action

        prompt = (
            "You are a property security advisor. In one concise imperative sentence "
            "(under 25 words), provide the best operator action for this drone alert.\n"
            f"Rule: {alert.rule_triggered} (Severity: {alert.severity})\n"
            f"Message: {alert.message}\n"
            f"Zone: {frame.zone}\n"
            f"Description: {frame.raw_description}"
        )
        enriched = call_gemini_text(prompt, temperature=0.2)
        return enriched if enriched else alert.recommended_action

    def _build_alert(
        self,
        frame: IndexedFrame,
        severity: str,
        rule_triggered: str,
        message: str,
        recommended_action: str,
    ) -> SecurityAlert:
        alert = SecurityAlert(
            alert_id=self._next_alert_id(),
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            severity=severity,  # type: ignore[arg-type]
            rule_triggered=rule_triggered,
            message=message,
            recommended_action=recommended_action,
        )
        if self.use_llm:
            alert = alert.model_copy(
                update={
                    "recommended_action": self._enrich_recommendation(alert, frame)
                }
            )
        return alert

    def _update_state(self, frame: IndexedFrame) -> None:
        hh_mm = _format_hhmm(frame.timestamp)
        for obj in frame.objects_detected:
            self.entity_history.setdefault(obj, []).append(
                {
                    "frame_id": frame.frame_id,
                    "timestamp": frame.timestamp,
                    "time": hh_mm,
                    "zone": frame.zone,
                }
            )

        if "person" in frame.objects_detected and _is_after_hours(frame.timestamp):
            self.recent_person_events.append(
                {
                    "frame_id": frame.frame_id,
                    "timestamp": frame.timestamp,
                    "time": hh_mm,
                    "zone": frame.zone,
                    "description": frame.raw_description,
                }
            )

    def _evaluate_rules(
        self, raw: RawFrameInput, frame: IndexedFrame
    ) -> list[SecurityAlert]:
        alerts: list[SecurityAlert] = []
        desc_lower = raw.frame_description.lower()

        # 1. REPEAT_VEHICLE_VISIT (LOW)
        for vehicle in _extract_specific_vehicles(frame.objects_detected):
            sightings = self.entity_history.get(vehicle, [])
            if len(sightings) >= 2:
                times = ", ".join(s["time"] for s in sightings)
                display_name = vehicle.title()
                alerts.append(
                    self._build_alert(
                        frame=frame,
                        severity="LOW",
                        rule_triggered="REPEAT_VEHICLE_VISIT",
                        message=(
                            f"{display_name} spotted {len(sightings)} times today "
                            f"({times})."
                        ),
                        recommended_action=(
                            "Confirm vehicle authorization with residents or site log "
                            "and monitor for further visits."
                        ),
                    )
                )

        # 2. AFTER_HOURS_PERSON (HIGH)
        has_person = "person" in frame.objects_detected
        after_hours = _is_after_hours(raw.timestamp)
        if has_person and after_hours and _is_sensitive_zone(raw.telemetry.zone):
            alerts.append(
                self._build_alert(
                    frame=frame,
                    severity="HIGH",
                    rule_triggered="AFTER_HOURS_PERSON",
                    message=(
                        f"After-hours person detected at {raw.telemetry.zone} "
                        f"at {_format_hhmm(raw.timestamp)}."
                    ),
                    recommended_action=(
                        "Verify live video feed, activate perimeter lighting, "
                        "and prepare to notify on-site security."
                    ),
                )
            )

        # 3. LOITERING_ESCALATION (CRITICAL)
        if has_person and after_hours:
            matched_keywords = [kw for kw in _LOITERING_KEYWORDS if kw in desc_lower]
            consecutive_after_hours = len(self.recent_person_events) >= 2
            if consecutive_after_hours or matched_keywords:
                details: list[str] = []
                if consecutive_after_hours:
                    first_dt = datetime.fromisoformat(
                        self.recent_person_events[0]["timestamp"]
                    )
                    curr_dt = datetime.fromisoformat(raw.timestamp)
                    elapsed_min = max(0, int((curr_dt - first_dt).total_seconds() // 60))
                    zones_seen = list(
                        dict.fromkeys(e["zone"] for e in self.recent_person_events)
                    )
                    zone_trail = " -> ".join(zones_seen)
                    details.append(
                        f"persisted across {len(self.recent_person_events)} after-hours "
                        f"frames ({elapsed_min} min; path: {zone_trail})"
                    )
                if matched_keywords:
                    details.append(f"indicators: {', '.join(matched_keywords)}")

                detail_str = "; ".join(details)
                alerts.append(
                    self._build_alert(
                        frame=frame,
                        severity="CRITICAL",
                        rule_triggered="LOITERING_ESCALATION",
                        message=(
                            f"Critical loitering/tampering escalation at "
                            f"{raw.telemetry.zone} ({detail_str})."
                        ),
                        recommended_action=(
                            "Dispatch security or law enforcement immediately, "
                            "trigger audible deterrent, and preserve clip evidence."
                        ),
                    )
                )

        # 4. LOW_BATTERY_RTD (MEDIUM)
        if raw.telemetry.battery_pct < 20.0:
            alerts.append(
                self._build_alert(
                    frame=frame,
                    severity="MEDIUM",
                    rule_triggered="LOW_BATTERY_RTD",
                    message=(
                        f"Drone battery critically low at {raw.telemetry.battery_pct:.0f}% "
                        f"in {raw.telemetry.zone}; returning to dock."
                    ),
                    recommended_action=(
                        "Allow automated return-to-dock to complete and hand off "
                        "active monitoring to fixed perimeter cameras."
                    ),
                )
            )

        return alerts

    def process_frame(
        self, raw: RawFrameInput
    ) -> tuple[IndexedFrame, list[SecurityAlert]]:
        """Analyze, index, update stateful memory, evaluate rules, and persist alerts."""
        indexed_frame = analyze_text_frame(raw, use_llm=self.use_llm)
        self.db.insert_frame(indexed_frame)
        self._update_state(indexed_frame)

        new_alerts = self._evaluate_rules(raw, indexed_frame)
        for alert in new_alerts:
            self.db.insert_alert(alert)

        return indexed_frame, new_alerts

    def run_patrol(self, frames: list[RawFrameInput]) -> dict[str, Any]:
        """Process a sequence of frames and return aggregate patrol metrics."""
        severity_counts: Counter[str] = Counter()
        rule_counts: Counter[str] = Counter()
        min_battery: float | None = None

        for raw in frames:
            indexed_frame, new_alerts = self.process_frame(raw)
            if min_battery is None or indexed_frame.battery_pct < min_battery:
                min_battery = indexed_frame.battery_pct
            for alert in new_alerts:
                severity_counts[alert.severity] += 1
                rule_counts[alert.rule_triggered] += 1

        repeat_vehicles = {
            entity: len(sightings)
            for entity, sightings in self.entity_history.items()
            if _SPECIFIC_VEHICLE_PATTERN.search(entity) and len(sightings) >= 2
        }

        return {
            "frames_processed": len(frames),
            "total_alerts": sum(severity_counts.values()),
            "alerts_by_severity": {
                "LOW": severity_counts["LOW"],
                "MEDIUM": severity_counts["MEDIUM"],
                "HIGH": severity_counts["HIGH"],
                "CRITICAL": severity_counts["CRITICAL"],
            },
            "alerts_by_rule": dict(rule_counts),
            "repeat_vehicles": repeat_vehicles,
            "min_battery_pct": min_battery,
        }
