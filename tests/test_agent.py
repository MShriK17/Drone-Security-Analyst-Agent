"""End-to-end behavioral tests for Phase 2 agent, analyzer, alerts, and Q&A."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import DroneSecurityAnalystAgent
from src.analyzer import analyze_image_frame, analyze_text_frame
from src.database import SQLiteFrameIndex
from src.models import RawFrameInput, Telemetry
from src.qa_engine import answer_question, generate_patrol_summary

DATASET_PATH = PROJECT_ROOT / "data" / "simulated_patrol.json"


def _load_patrol() -> list[RawFrameInput]:
    raw_items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return [RawFrameInput.model_validate(item) for item in raw_items]


@pytest.fixture
def patrol_run() -> tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]:
    db = SQLiteFrameIndex(":memory:")
    agent = DroneSecurityAnalystAgent(db=db, use_llm=False)
    frames = _load_patrol()
    metrics = agent.run_patrol(frames)
    yield db, agent, metrics
    db.close()


class TestAnalyzer:
    def test_analyze_text_frame_extracts_objects_and_summary(self) -> None:
        frames = _load_patrol()
        f150_frame = analyze_text_frame(frames[3], use_llm=False)
        assert "blue ford f150" in f150_frame.objects_detected
        assert "garage" in f150_frame.activity_summary.lower()
        assert "12:00" in f150_frame.activity_summary

        dusk_frame = analyze_text_frame(frames[5], use_llm=False)
        assert "person" not in dusk_frame.objects_detected

    def test_analyze_image_frame_requires_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        telemetry = Telemetry(
            zone="main_gate",
            lat=37.7749,
            lon=-122.4194,
            altitude_m=12.0,
            battery_pct=85.0,
        )
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            analyze_image_frame(
                image_bytes=b"\x89PNG\r\n\x1a\nfake",
                telemetry=telemetry,
                timestamp="2026-12-23T12:00:00",
                frame_id="FRM-IMG-001",
            )


class TestAgentEndToEnd:
    def test_all_ten_frames_indexed_and_metrics_accurate(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, metrics = patrol_run
        indexed = db.query_frames()
        assert len(indexed) == 10
        assert metrics["frames_processed"] == 10
        assert metrics["min_battery_pct"] == 18.0
        assert metrics["repeat_vehicles"].get("blue ford f150") == 2

    def test_no_false_positives_on_normal_daytime_activity(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, _ = patrol_run
        alerts_by_frame: dict[str, list] = {}
        for alert in db.get_all_alerts():
            alerts_by_frame.setdefault(alert.frame_id, []).append(alert)

        for normal_id in ("FRM-001", "FRM-003", "FRM-005", "FRM-006"):
            assert alerts_by_frame.get(normal_id, []) == [], (
                f"Expected zero alerts for {normal_id}"
            )

    def test_repeat_vehicle_alert_on_frm_004(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, _ = patrol_run
        frm004_alerts = [a for a in db.get_all_alerts() if a.frame_id == "FRM-004"]
        assert len(frm004_alerts) == 1
        alert = frm004_alerts[0]
        assert alert.rule_triggered == "REPEAT_VEHICLE_VISIT"
        assert alert.severity == "LOW"
        assert "blue ford f150" in alert.message.lower()
        assert "2 times" in alert.message.lower()
        assert "08:30" in alert.message
        assert "12:00" in alert.message

    def test_midnight_incident_escalation_alerts(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, _ = patrol_run
        alerts = db.get_all_alerts()

        frm007 = [a for a in alerts if a.frame_id == "FRM-007"]
        assert any(
            a.rule_triggered == "AFTER_HOURS_PERSON" and a.severity == "HIGH"
            for a in frm007
        )
        assert not any(a.rule_triggered == "LOITERING_ESCALATION" for a in frm007)

        frm008 = [a for a in alerts if a.frame_id == "FRM-008"]
        assert any(
            a.rule_triggered == "LOITERING_ESCALATION" and a.severity == "CRITICAL"
            for a in frm008
        )

        frm009 = [a for a in alerts if a.frame_id == "FRM-009"]
        assert any(
            a.rule_triggered == "LOITERING_ESCALATION" and a.severity == "CRITICAL"
            for a in frm009
        )

    def test_low_battery_alert_on_frm_010(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, _ = patrol_run
        frm010 = [a for a in db.get_all_alerts() if a.frame_id == "FRM-010"]
        assert len(frm010) == 1
        assert frm010[0].rule_triggered == "LOW_BATTERY_RTD"
        assert frm010[0].severity == "MEDIUM"
        assert "18%" in frm010[0].message


class TestQAEngine:
    def test_generate_patrol_summary_is_single_sentence(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, _ = patrol_run
        summary = generate_patrol_summary(db, use_llm=False)
        assert summary.strip() != ""
        assert summary.endswith(".")
        assert "\n" not in summary
        # Single sentence check (allow at most one terminal period).
        assert summary.count(".") == 1
        lower = summary.lower()
        assert "blue ford f150" in lower
        assert "18%" in lower
        assert "critical" in lower

    def test_answer_question_objects_and_vehicle_and_midnight(
        self, patrol_run: tuple[SQLiteFrameIndex, DroneSecurityAnalystAgent, dict]
    ) -> None:
        db, _, _ = patrol_run

        objects_answer = answer_question("What objects were in the video?", db, use_llm=False)
        lower_obj = objects_answer.lower()
        assert "blue ford f150" in lower_obj
        assert "delivery van" in lower_obj
        assert "stray dog" in lower_obj
        assert "flashlight" in lower_obj

        f150_answer = answer_question("blue ford f150", db, use_llm=False)
        lower_f150 = f150_answer.lower()
        assert "2 times" in lower_f150 or "2 matching" in lower_f150
        assert "08:30" in f150_answer
        assert "12:00" in f150_answer

        midnight_answer = answer_question("What happened at midnight?", db, use_llm=False)
        lower_mid = midnight_answer.lower()
        assert "frm-007" in lower_mid
        assert "frm-008" in lower_mid
        assert "frm-009" in lower_mid
        assert "critical" in lower_mid
