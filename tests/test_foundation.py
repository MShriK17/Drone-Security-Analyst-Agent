"""Unit tests for Phase 1 foundation: dataset, Pydantic models, and SQLite index."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database import SQLiteFrameIndex
from src.models import IndexedFrame, RawFrameInput, SecurityAlert, Telemetry

DATASET_PATH = PROJECT_ROOT / "data" / "simulated_patrol.json"


def _sample_indexed_frames() -> list[IndexedFrame]:
    return [
        IndexedFrame(
            frame_id="FRM-001",
            timestamp="2026-12-23T07:15:00",
            zone="main_gate",
            objects_detected=["delivery van", "driver", "parcel"],
            activity_summary="Delivery van drops off a parcel at the main gate.",
            raw_description="White delivery van paused outside the main gate.",
            altitude_m=15.0,
            battery_pct=94.0,
        ),
        IndexedFrame(
            frame_id="FRM-002",
            timestamp="2026-12-23T08:30:00",
            zone="garage",
            objects_detected=["Blue Ford F150", "driver", "toolbox"],
            activity_summary="Blue Ford F150 arrives at garage for first visit.",
            raw_description="Blue Ford F150 pickup truck pulls into the garage driveway.",
            altitude_m=12.5,
            battery_pct=86.0,
        ),
        IndexedFrame(
            frame_id="FRM-004",
            timestamp="2026-12-23T12:00:00",
            zone="garage",
            objects_detected=["Blue Ford F150"],
            activity_summary="Blue Ford F150 returns to garage for second visit.",
            raw_description="Blue Ford F150 pickup truck returns to the garage apron.",
            altitude_m=12.0,
            battery_pct=92.0,
        ),
        IndexedFrame(
            frame_id="FRM-007",
            timestamp="2026-12-23T23:55:00",
            zone="main_gate",
            objects_detected=["person", "dark hoodie"],
            activity_summary="After-hours person approaches main gate.",
            raw_description="Unknown person in a dark hoodie approaches the main gate.",
            altitude_m=14.0,
            battery_pct=42.0,
        ),
        IndexedFrame(
            frame_id="FRM-009",
            timestamp="2026-12-24T00:06:00",
            zone="east_perimeter",
            objects_detected=["person", "dark hoodie", "flashlight"],
            activity_summary="Person moves along east perimeter with flashlight.",
            raw_description="Person in a dark hoodie moves along the east perimeter fence carrying a bright flashlight.",
            altitude_m=13.0,
            battery_pct=26.0,
        ),
    ]


def _sample_alert() -> SecurityAlert:
    return SecurityAlert(
        alert_id="ALT-001",
        frame_id="FRM-007",
        timestamp="2026-12-23T23:55:00",
        severity="HIGH",
        rule_triggered="after_hours_person_at_gate",
        message="Unknown person detected at main_gate after hours.",
        recommended_action="Verify live feed and prepare security dispatch.",
    )


class TestDatasetLoading:
    def test_simulated_patrol_loads_and_validates(self) -> None:
        raw_items = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        assert isinstance(raw_items, list)
        assert len(raw_items) == 10

        frames = [RawFrameInput.model_validate(item) for item in raw_items]
        timestamps = [datetime.fromisoformat(f.timestamp) for f in frames]
        assert timestamps == sorted(timestamps)

        descriptions = " ".join(f.frame_description.lower() for f in frames)
        assert "delivery van" in descriptions
        assert "stray dog" in descriptions
        assert "maintenance workers" in descriptions
        assert "dark hoodie" in descriptions
        assert "latch" in descriptions
        assert "flashlight" in descriptions

        f150_garage_visits = [
            f
            for f in frames
            if f.telemetry.zone == "garage" and "blue ford f150" in f.frame_description.lower()
        ]
        assert len(f150_garage_visits) == 2
        assert f150_garage_visits[0].timestamp.endswith("08:30:00")
        assert f150_garage_visits[1].timestamp.endswith("12:00:00")

        low_battery_frames = [f for f in frames if f.telemetry.battery_pct == 18.0]
        assert len(low_battery_frames) == 1
        assert low_battery_frames[0].timestamp.endswith("00:12:00")
        assert low_battery_frames[0].telemetry.zone == "dock"


class TestPydanticValidation:
    def test_telemetry_rejects_out_of_range_values(self) -> None:
        with pytest.raises(ValidationError):
            Telemetry(zone="gate", lat=95.0, lon=0.0, altitude_m=10.0, battery_pct=50.0)

        with pytest.raises(ValidationError):
            Telemetry(zone="gate", lat=0.0, lon=181.0, altitude_m=10.0, battery_pct=50.0)

        with pytest.raises(ValidationError):
            Telemetry(zone="gate", lat=0.0, lon=0.0, altitude_m=-1.0, battery_pct=50.0)

        with pytest.raises(ValidationError):
            Telemetry(zone="gate", lat=0.0, lon=0.0, altitude_m=10.0, battery_pct=105.0)

        with pytest.raises(ValidationError):
            Telemetry(zone="gate", lat=0.0, lon=0.0, altitude_m=10.0, battery_pct=-5.0)

    def test_models_forbid_extra_fields_and_invalid_timestamps(self) -> None:
        with pytest.raises(ValidationError):
            RawFrameInput(
                frame_id="FRM-X",
                timestamp="not-a-timestamp",
                telemetry=Telemetry(
                    zone="garage", lat=37.0, lon=-122.0, altitude_m=10.0, battery_pct=80.0
                ),
                frame_description="Test frame",
            )

        with pytest.raises(ValidationError):
            IndexedFrame(
                frame_id="FRM-X",
                timestamp="2026-12-23T10:00:00",
                zone="garage",
                objects_detected=["car"],
                activity_summary="Car parked.",
                raw_description="Sedan in garage.",
                altitude_m=10.0,
                battery_pct=80.0,
                unexpected_field="nope",  # type: ignore[call-arg]
            )

    def test_indexed_frame_strips_empty_objects(self) -> None:
        frame = IndexedFrame(
            frame_id="FRM-TRIM",
            timestamp="2026-12-23T10:00:00",
            zone="garage",
            objects_detected=["  car ", "", "   ", "driver"],
            activity_summary="Car with driver.",
            raw_description="Car with driver parked.",
            altitude_m=10.0,
            battery_pct=80.0,
        )
        assert frame.objects_detected == ["car", "driver"]

    def test_security_alert_severity_validation(self) -> None:
        alert = _sample_alert()
        assert alert.severity == "HIGH"

        with pytest.raises(ValidationError):
            SecurityAlert(
                alert_id="ALT-BAD",
                frame_id="FRM-007",
                timestamp="2026-12-23T23:55:00",
                severity="URGENT",  # type: ignore[arg-type]
                rule_triggered="test_rule",
                message="Invalid severity test.",
                recommended_action="None.",
            )


class TestSQLiteFrameIndex:
    @pytest.fixture
    def db(self, tmp_path: Path) -> SQLiteFrameIndex:
        index = SQLiteFrameIndex(tmp_path / "test_patrol.db")
        index.init_db()
        return index

    def test_insert_and_query_all_frames_sorted(self, db: SQLiteFrameIndex) -> None:
        frames = _sample_indexed_frames()
        for frame in reversed(frames):
            db.insert_frame(frame)

        results = db.query_frames()
        assert [f.frame_id for f in results] == [f.frame_id for f in frames]
        assert results[1].objects_detected == ["Blue Ford F150", "driver", "toolbox"]

    def test_query_by_object_keyword_case_insensitive(self, db: SQLiteFrameIndex) -> None:
        for frame in _sample_indexed_frames():
            db.insert_frame(frame)

        f150_results = db.query_frames(object_keyword="ford f150")
        assert [f.frame_id for f in f150_results] == ["FRM-002", "FRM-004"]

        flashlight_results = db.query_frames(object_keyword="FLASHLIGHT")
        assert [f.frame_id for f in flashlight_results] == ["FRM-009"]

        van_results = db.query_frames(object_keyword="parcel")
        assert [f.frame_id for f in van_results] == ["FRM-001"]

    def test_query_by_zone_and_time_range_across_midnight(
        self, db: SQLiteFrameIndex
    ) -> None:
        for frame in _sample_indexed_frames():
            db.insert_frame(frame)

        garage_results = db.query_frames(zone="GARAGE")
        assert [f.frame_id for f in garage_results] == ["FRM-002", "FRM-004"]

        midnight_results = db.query_frames(
            start_time="2026-12-23T23:50:00",
            end_time="2026-12-24T00:10:00",
        )
        assert [f.frame_id for f in midnight_results] == ["FRM-007", "FRM-009"]

        combined_results = db.query_frames(
            object_keyword="person",
            zone="east_perimeter",
            start_time="2026-12-24T00:00:00",
            end_time="2026-12-24T00:15:00",
        )
        assert [f.frame_id for f in combined_results] == ["FRM-009"]

        empty_results = db.query_frames(object_keyword="helicopter")
        assert empty_results == []

    def test_insert_alert_get_all_and_clear_db(self, db: SQLiteFrameIndex) -> None:
        for frame in _sample_indexed_frames():
            db.insert_frame(frame)

        alert1 = _sample_alert()
        alert2 = SecurityAlert(
            alert_id="ALT-002",
            frame_id="FRM-009",
            timestamp="2026-12-24T00:06:00",
            severity="CRITICAL",
            rule_triggered="perimeter_intrusion_flashlight",
            message="Person moving along east perimeter with flashlight.",
            recommended_action="Dispatch security immediately.",
        )
        db.insert_alert(alert2)
        db.insert_alert(alert1)

        alerts = db.get_all_alerts()
        assert [a.alert_id for a in alerts] == ["ALT-001", "ALT-002"]

        # Verify clear_db empties both tables
        db.clear_db()
        assert db.query_frames() == []
        assert db.get_all_alerts() == []

    def test_in_memory_database_support(self) -> None:
        index = SQLiteFrameIndex(":memory:")
        try:
            index.init_db()
            index.insert_frame(_sample_indexed_frames()[0])
            assert len(index.query_frames(zone="main_gate")) == 1
        finally:
            index.close()
