"""Strict Pydantic v2 data models for the Drone Security Analyst Agent."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_iso_timestamp(value: str) -> str:
    """Validate that a timestamp string is valid ISO-8601 format."""
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    return value


class Telemetry(BaseModel):
    """Drone telemetry snapshot captured alongside a frame."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    zone: str = Field(..., min_length=1, description="Property zone name.")
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees.")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees.")
    altitude_m: float = Field(..., ge=0.0, description="Altitude above ground in meters.")
    battery_pct: float = Field(..., ge=0.0, le=100.0, description="Battery percentage (0-100).")


class RawFrameInput(BaseModel):
    """Raw incoming frame and associated drone telemetry."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    frame_id: str = Field(..., min_length=1, description="Unique frame identifier.")
    timestamp: str = Field(..., min_length=1, description="ISO-8601 timestamp string.")
    telemetry: Telemetry
    frame_description: str = Field(
        ..., min_length=1, description="Text description of the captured video frame."
    )

    @field_validator("timestamp")
    @classmethod
    def check_timestamp(cls, value: str) -> str:
        return _validate_iso_timestamp(value)


class IndexedFrame(BaseModel):
    """Structured, fused frame record stored in the SQLite index."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    frame_id: str = Field(..., min_length=1, description="Unique frame identifier.")
    timestamp: str = Field(..., min_length=1, description="ISO-8601 timestamp string.")
    zone: str = Field(..., min_length=1, description="Property zone name.")
    objects_detected: list[str] = Field(
        ..., description="Normalized list of detected objects/entities."
    )
    activity_summary: str = Field(
        ..., min_length=1, description="Concise summary of observed activity."
    )
    raw_description: str = Field(
        ..., min_length=1, description="Original visual frame description."
    )
    altitude_m: float = Field(..., ge=0.0, description="Altitude above ground in meters.")
    battery_pct: float = Field(..., ge=0.0, le=100.0, description="Battery percentage (0-100).")

    @field_validator("timestamp")
    @classmethod
    def check_timestamp(cls, value: str) -> str:
        return _validate_iso_timestamp(value)

    @field_validator("objects_detected")
    @classmethod
    def strip_objects(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item.strip()]


class SecurityAlert(BaseModel):
    """Deterministic or LLM-enriched security/safety alert."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    alert_id: str = Field(..., min_length=1, description="Unique alert identifier.")
    frame_id: str = Field(..., min_length=1, description="Triggering frame identifier.")
    timestamp: str = Field(..., min_length=1, description="ISO-8601 timestamp string.")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        ..., description="Alert severity tier."
    )
    rule_triggered: str = Field(..., min_length=1, description="Name or ID of triggered rule.")
    message: str = Field(..., min_length=1, description="Human-readable alert message.")
    recommended_action: str = Field(
        ..., min_length=1, description="Suggested operator response."
    )

    @field_validator("timestamp")
    @classmethod
    def check_timestamp(cls, value: str) -> str:
        return _validate_iso_timestamp(value)
