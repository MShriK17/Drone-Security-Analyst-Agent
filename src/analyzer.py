"""Frame and VLM analyzer with graceful Gemini + deterministic fallback."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

from src.models import IndexedFrame, RawFrameInput, Telemetry

# Load .env once when module is imported (never overrides explicit shell env vars).
load_dotenv(override=False)

# Note: gemini-helium replaces the deprecated gemini-2.5-flash model.
DEFAULT_GEMINI_MODEL = "gemini-helium"

_COLOR_VEHICLE_PATTERN = re.compile(
    r"\b(?:white|black|blue|red|green|silver|gray|grey|brown|yellow|orange)\s+"
    r"(?:ford|toyota|honda|chevy|chevrolet|nissan|dodge|ram|jeep|tesla|bmw|mercedes)"
    r"(?:\s+[a-z0-9-]+)?\b",
    re.IGNORECASE,
)

_MAKE_MODEL_PATTERN = re.compile(
    r"\b(?:ford\s+f-?150|toyota\s+camry|honda\s+civic|chevy\s+silverado|"
    r"chevrolet\s+silverado|dodge\s+ram|tesla\s+model\s+[3syx])\b",
    re.IGNORECASE,
)

_KEYWORD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("delivery van", re.compile(r"\bdelivery\s+van\b", re.IGNORECASE)),
    ("pickup truck", re.compile(r"\bpickup\s+truck\b", re.IGNORECASE)),
    ("cargo van", re.compile(r"\bcargo\s+van\b", re.IGNORECASE)),
    ("box truck", re.compile(r"\bbox\s+truck\b", re.IGNORECASE)),
    ("sedan", re.compile(r"\bsedan\b", re.IGNORECASE)),
    ("suv", re.compile(r"\bsuv\b", re.IGNORECASE)),
    ("motorcycle", re.compile(r"\bmotorcycle\b", re.IGNORECASE)),
    ("bicycle", re.compile(r"\bbicycle\b", re.IGNORECASE)),
    ("maintenance workers", re.compile(r"\bmaintenance\s+workers?\b", re.IGNORECASE)),
    ("driver", re.compile(r"\bdriver\b", re.IGNORECASE)),
    ("person", re.compile(r"\bperson\b", re.IGNORECASE)),
    ("dark hoodie", re.compile(r"\bdark\s+hoodie\b", re.IGNORECASE)),
    ("yellow vest", re.compile(r"\byellow\s+vests?\b", re.IGNORECASE)),
    ("hard hat", re.compile(r"\bhard\s+hats?\b", re.IGNORECASE)),
    ("stray dog", re.compile(r"\bstray\s+dog\b", re.IGNORECASE)),
    ("dog", re.compile(r"\bdog\b", re.IGNORECASE)),
    ("cat", re.compile(r"\bcat\b", re.IGNORECASE)),
    ("flashlight", re.compile(r"\bflashlight\b", re.IGNORECASE)),
    ("parcel", re.compile(r"\bparcel\b", re.IGNORECASE)),
    ("toolbox", re.compile(r"\btoolbox\b", re.IGNORECASE)),
    ("latch", re.compile(r"\blatch\b", re.IGNORECASE)),
    ("drone", re.compile(r"\bdrone\b", re.IGNORECASE)),
]

_NEGATED_PERSON_PATTERN = re.compile(
    r"\bno\s+(?:vehicles?\s+or\s+)?(?:person|people|pedestrians?)\b",
    re.IGNORECASE,
)

_LOITER_TERMS = ("loitering", "latch", "flashlight", "looking over", "testing")


def get_gemini_api_key() -> str | None:
    """Return configured GEMINI_API_KEY or None if absent/blank."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return api_key or None


def get_gemini_model() -> str:
    """Return configured Gemini model name, defaulting to gemini-helium."""
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL


def create_gemini_client() -> Any | None:
    """Create a google-genai Client when GEMINI_API_KEY is configured."""
    api_key = get_gemini_api_key()
    if not api_key:
        return None
    try:
        from google import genai

        return genai.Client(api_key=api_key)
    except Exception:
        return None


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def call_gemini_text(
    prompt: str,
    *,
    json_mode: bool = False,
    temperature: float = 0.2,
) -> str | None:
    """Call Gemini for text generation, returning None on missing key or error."""
    client = create_gemini_client()
    if client is None:
        return None

    try:
        from google.genai import types

        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        response = client.models.generate_content(
            model=get_gemini_model(),
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = getattr(response, "text", None)
        return text.strip() if isinstance(text, str) and text.strip() else None
    except Exception:
        return None


def _detect_image_mime_type(image_bytes: bytes) -> str:
    """Infer MIME type from common image file signatures."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/jpeg"


def _format_hhmm(timestamp: str) -> str:
    return datetime.fromisoformat(timestamp).strftime("%H:%M")


def _extract_objects_deterministic(description: str) -> list[str]:
    """Deterministically extract normalized lowercase objects from text."""
    objects: list[str] = []

    def _add(label: str) -> None:
        norm = re.sub(r"\s+", " ", label.strip().lower())
        if norm and norm not in objects:
            objects.append(norm)

    # Specific color + make + model vehicles first (e.g., "blue ford f150").
    for match in _COLOR_VEHICLE_PATTERN.finditer(description):
        _add(match.group(0))

    if not any("ford" in obj or "toyota" in obj or "honda" in obj for obj in objects):
        for match in _MAKE_MODEL_PATTERN.finditer(description):
            _add(match.group(0))

    has_negated_person = bool(_NEGATED_PERSON_PATTERN.search(description))

    for label, pattern in _KEYWORD_PATTERNS:
        if label == "person" and has_negated_person and not re.search(
            r"\bperson\b", _NEGATED_PERSON_PATTERN.sub("", description), re.IGNORECASE
        ):
            continue
        if label == "dog" and "stray dog" in objects:
            continue
        if pattern.search(description):
            _add(label)

    # Also treat "pedestrian" (when not negated) as a person sighting.
    cleaned_desc = _NEGATED_PERSON_PATTERN.sub("", description)
    if "person" not in objects and re.search(r"\bpedestrians?\b", cleaned_desc, re.IGNORECASE):
        _add("person")

    return objects


def _build_activity_summary(
    raw: RawFrameInput, objects_detected: list[str]
) -> str:
    """Create a concise one-line activity summary from telemetry and objects."""
    hh_mm = _format_hhmm(raw.timestamp)
    zone = raw.telemetry.zone
    desc_lower = raw.frame_description.lower()

    if "drone" in objects_detected and raw.telemetry.battery_pct < 20:
        return (
            f"Drone returning to {zone} with {raw.telemetry.battery_pct:.0f}% "
            f"battery, {hh_mm}."
        )

    if not objects_detected:
        return f"Routine clear sweep at {zone}, {hh_mm}."

    primary = objects_detected[0]
    display_primary = primary.title()
    if "f150" in primary:
        display_primary = display_primary.replace("F150", "F150")

    if primary == "person":
        qualifier = " (dark hoodie)" if "dark hoodie" in objects_detected else ""
        if "flashlight" in objects_detected:
            return f"Person{qualifier} moving with flashlight at {zone}, {hh_mm}."
        if "latch" in desc_lower or "loitering" in desc_lower:
            return f"Person{qualifier} loitering and testing latch at {zone}, {hh_mm}."
        return f"Person{qualifier} spotted at {zone}, {hh_mm}."

    return f"{display_primary} spotted at {zone}, {hh_mm}."


def analyze_text_frame(raw: RawFrameInput, use_llm: bool = False) -> IndexedFrame:
    """Analyze a text-described frame into a structured IndexedFrame."""
    if use_llm and get_gemini_api_key():
        prompt = (
            "You are a drone security frame analyst. Extract structured data from "
            "the following frame description and telemetry.\n"
            "Return ONLY a JSON object with keys:\n"
            '- "objects_detected": array of concise lowercase object strings '
            '(e.g., "blue ford f150", "delivery van", "person", "dark hoodie", '
            '"stray dog", "flashlight")\n'
            '- "activity_summary": one concise sentence noting the primary object, '
            "zone, and HH:MM time.\n\n"
            f"Frame ID: {raw.frame_id}\n"
            f"Timestamp: {raw.timestamp}\n"
            f"Zone: {raw.telemetry.zone}\n"
            f"Altitude (m): {raw.telemetry.altitude_m}\n"
            f"Battery (%): {raw.telemetry.battery_pct}\n"
            f"Description: {raw.frame_description}"
        )
        llm_text = call_gemini_text(prompt, json_mode=True)
        if llm_text:
            try:
                parsed = json.loads(_strip_json_fences(llm_text))
                objects = [
                    str(item).strip().lower()
                    for item in parsed.get("objects_detected", [])
                    if str(item).strip()
                ]
                summary = str(parsed.get("activity_summary", "")).strip()
                if summary:
                    return IndexedFrame(
                        frame_id=raw.frame_id,
                        timestamp=raw.timestamp,
                        zone=raw.telemetry.zone,
                        objects_detected=objects,
                        activity_summary=summary,
                        raw_description=raw.frame_description,
                        altitude_m=raw.telemetry.altitude_m,
                        battery_pct=raw.telemetry.battery_pct,
                    )
            except Exception:
                pass

    objects_detected = _extract_objects_deterministic(raw.frame_description)
    summary = _build_activity_summary(raw, objects_detected)

    return IndexedFrame(
        frame_id=raw.frame_id,
        timestamp=raw.timestamp,
        zone=raw.telemetry.zone,
        objects_detected=objects_detected,
        activity_summary=summary,
        raw_description=raw.frame_description,
        altitude_m=raw.telemetry.altitude_m,
        battery_pct=raw.telemetry.battery_pct,
    )


def analyze_image_frame(
    image_bytes: bytes,
    telemetry: Telemetry,
    timestamp: str,
    frame_id: str,
) -> IndexedFrame:
    """Analyze an uploaded security/aerial image using Gemini Vision."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file "
            "or environment before calling analyze_image_frame()."
        )

    if not image_bytes:
        raise ValueError("image_bytes must be non-empty.")

    from google import genai
    from google.genai import types

    mime_type = _detect_image_mime_type(image_bytes)
    client = genai.Client(api_key=api_key)

    prompt = (
        "You are a drone security vision analyst. Inspect this aerial/security "
        "camera frame and respond with ONLY a JSON object containing:\n"
        '- "raw_description": factual 1-2 sentence visual description of what is visible.\n'
        '- "objects_detected": array of concise lowercase object strings '
        '(e.g., "blue ford f150", "person", "delivery van", "flashlight", "stray dog").\n'
        '- "activity_summary": concise one-line summary including zone and HH:MM time.\n\n'
        f"Context: frame_id={frame_id}, timestamp={timestamp}, zone={telemetry.zone}, "
        f"altitude_m={telemetry.altitude_m}, battery_pct={telemetry.battery_pct}."
    )

    response = client.models.generate_content(
        model=get_gemini_model(),
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )

    raw_text = getattr(response, "text", None)
    if not raw_text:
        raise RuntimeError("Gemini Vision returned an empty response.")

    parsed = json.loads(_strip_json_fences(raw_text))
    raw_description = str(parsed.get("raw_description", "")).strip() or "Visual frame analyzed."
    objects_detected = [
        str(item).strip().lower()
        for item in parsed.get("objects_detected", [])
        if str(item).strip()
    ]
    activity_summary = str(parsed.get("activity_summary", "")).strip() or (
        f"Visual observation at {telemetry.zone}, {_format_hhmm(timestamp)}."
    )

    return IndexedFrame(
        frame_id=frame_id,
        timestamp=timestamp,
        zone=telemetry.zone,
        objects_detected=objects_detected,
        activity_summary=activity_summary,
        raw_description=raw_description,
        altitude_m=telemetry.altitude_m,
        battery_pct=telemetry.battery_pct,
    )
