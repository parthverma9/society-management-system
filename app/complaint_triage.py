"""
AI complaint triage for a society management app (Groq version).

Needs these values in the .env file (main project folder):
    GROQ_API_KEY=gsk_your_key_here
    GROQ_MODEL=openai/gpt-oss-120b
"""
from dotenv import load_dotenv

load_dotenv()

import json
import os
import re
import time
from enum import Enum

import groq
from fastapi import FastAPI
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# "missing" avoids a crash at startup if the key isn't set; the request then
# fails and the keyword fallback is used instead.
client = Groq(api_key=os.getenv("GROQ_API_KEY", "missing"))
app = FastAPI(title="Society App - Complaint Triage")


class Category(str, Enum):
    water_supply = "water_supply"
    plumbing = "plumbing"
    electrical = "electrical"
    lift = "lift"
    security = "security"
    cleaning = "cleaning"
    parking = "parking"
    noise = "noise"
    other = "other"


class Priority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    urgent = "urgent"


class ComplaintIn(BaseModel):
    flat_no: str
    text: str = Field(min_length=3, max_length=1000)


class TriageResult(BaseModel):
    category: Category
    priority: Priority
    summary_en: str          # English summary for the admin
    language: str            # e.g. "English", "Hindi", "Hinglish"
    needs_immediate_attention: bool
    source: str = "llm"      # "llm" or "fallback"


SYSTEM_PROMPT = """You triage complaints for an Indian apartment society.
Complaints may be in English, Hindi, or Hinglish.

Return ONLY a JSON object with these keys:
- category: one of water_supply, plumbing, electrical, lift, security, cleaning, parking, noise, other
- priority: one of low, medium, high, urgent
- summary_en: one-sentence English summary
- language: the language of the complaint
- needs_immediate_attention: true only for safety risks (fire, sparks, gas smell,
  people stuck in lift, flooding, intruders)

Rules:
- "water_supply" is for no water, water shortage, low pressure, empty tank, or tanker
  requests (the water supply itself). "plumbing" is for leaks, taps, pipes, drains, toilets
  and other fixtures. "paani nahi aa raha" is water_supply; "paani leak ho raha hai" is plumbing.
- Problems with the lift (including its lights, doors, buttons) are "lift", not "electrical".
- "electrical" is for wiring, switches, power cuts, and lights outside the lift.
- Use "other" only when nothing else fits (questions, requests, suggestions).

No explanation, no markdown fences."""


# WHO TO CALL for each category. Edit this to match your society.
ROUTING = {
    "water_supply": ["Secretary", "Water supply person"],
    "plumbing": ["Plumber"],
    "electrical": ["Electrician"],
    "lift": ["Lift technician", "Secretary"],
    "security": ["Security supervisor", "Secretary"],
    "cleaning": ["Housekeeping supervisor"],
    "parking": ["Secretary"],
    "noise": ["Secretary"],
    "other": ["Secretary"],
}


def who_to_contact(category: str) -> list:
    return ROUTING.get(category, ["Secretary"])


def mask_pii(text: str) -> str:
    """Remove phone numbers before sending text to an external API."""
    return re.sub(r"\+?\d[\d\s-]{8,}\d", "[PHONE]", text)


KEYWORD_RULES = {
    Category.water_supply: ["no water", "water shortage", "water supply", "water tank",
                            "low pressure", "tanker", "paani nahi", "paani nahin", "pani nahi"],
    Category.plumbing: ["leak", "water", "tap", "pipe", "paani", "drain"],
    Category.electrical: ["light", "power", "electric", "spark", "bijli", "wire"],
    Category.lift: ["lift", "elevator"],
    Category.security: ["theft", "stranger", "guard", "gate", "security"],
    Category.cleaning: ["garbage", "dirty", "kachra", "clean"],
    Category.parking: ["parking", "vehicle", "car blocked"],
    Category.noise: ["noise", "loud", "music", "shor"],
}


def fallback_triage(text: str) -> TriageResult:
    """Simple keyword rules, used when the LLM call fails."""
    lowered = text.lower()
    category = Category.other
    for cat, words in KEYWORD_RULES.items():
        if any(w in lowered for w in words):
            category = cat
            break
    urgent = any(w in lowered for w in ["fire", "spark", "gas", "stuck", "flood"])
    return TriageResult(
        category=category,
        priority=Priority.urgent if urgent else Priority.medium,
        summary_en=text[:120],
        language="unknown",
        needs_immediate_attention=urgent,
        source="fallback",
    )


def triage_with_llm(text: str, retries: int = 2) -> TriageResult:
    """Ask Groq to triage the complaint. Retries a couple of times on rate limits."""
    for attempt in range(retries + 1):
        try:
            extra = {}
            if "gpt-oss" in MODEL:
                # gpt-oss "thinks" before answering; keep that short and cheap
                extra["reasoning_effort"] = "low"
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                max_tokens=1000,  # thinking tokens count too, so leave plenty of room
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": mask_pii(text)},
                ],
                **extra,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            return TriageResult(**json.loads(raw))
        except groq.RateLimitError:
            if attempt == retries:
                raise
            time.sleep(5 * (attempt + 1))  # wait 5s, then 10s, then give up


@app.post("/complaints/triage", response_model=TriageResult)
def triage(complaint: ComplaintIn):
    try:
        return triage_with_llm(complaint.text)
    except Exception as e:
        print("LLM triage failed:", repr(e))
        return fallback_triage(complaint.text)