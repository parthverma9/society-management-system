"""Notice board: the admin posts, everyone logged in can read."""
import json
import re
from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from . import models
from .auth import get_current_user, require_role
from .complaint_triage import MODEL, client
from .database import get_db

router = APIRouter(prefix="/notices", tags=["notices"])


class NoticeIn(BaseModel):
    title: str = Field(min_length=3, max_length=150)
    body: str = Field(min_length=3, max_length=3000)
    is_urgent: bool = False


class NoticeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    body: str
    is_urgent: bool
    created_at: datetime


class DraftIn(BaseModel):
    text: str = Field(min_length=3, max_length=500)


DRAFT_PROMPT = """You write notices for an Indian apartment society.
The secretary gives you a rough note. Turn it into a polite, clear notice.

Return ONLY a JSON object with these keys:
- title: a short title
- body_en: the notice in English, 2 to 4 sentences
- body_hi: the same notice in Hindi (Devanagari script)

Do not invent dates, times, amounts or phone numbers that are not in the note.
No explanation, no markdown fences."""


def ask_for_draft(text: str) -> str:
    """Asks the LLM to write the notice. Returns the raw JSON text."""
    extra = {"reasoning_effort": "low"} if "gpt-oss" in MODEL else {}
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.3,
        max_tokens=2000,  # Hindi text and the model's thinking both use tokens
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": DRAFT_PROMPT},
            {"role": "user", "content": text},
        ],
        **extra,
    )
    return response.choices[0].message.content.strip()


@router.get("", response_model=List[NoticeOut])
def list_notices(
    db: Session = Depends(get_db),
    user: models.User = Depends(get_current_user),
):
    return db.query(models.Notice).order_by(models.Notice.created_at.desc()).all()


@router.post("", response_model=NoticeOut)
def create_notice(
    data: NoticeIn,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    notice = models.Notice(
        title=data.title.strip(),
        body=data.body.strip(),
        is_urgent=data.is_urgent,
        created_by=admin.id,
    )
    db.add(notice)
    db.commit()
    db.refresh(notice)
    return notice


@router.delete("/{notice_id}")
def delete_notice(
    notice_id: int,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    notice = db.get(models.Notice, notice_id)
    if not notice:
        raise HTTPException(status_code=404, detail="Notice not found")
    db.delete(notice)
    db.commit()
    return {"deleted": notice_id}


@router.post("/draft")
def draft_notice(
    data: DraftIn,
    admin: models.User = Depends(require_role("admin")),
):
    """AI drafts a notice from a rough note. The admin edits it before posting."""
    try:
        raw = ask_for_draft(data.text)
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        draft = json.loads(raw)
        return {
            "title": str(draft["title"]),
            "body_en": str(draft["body_en"]),
            "body_hi": str(draft.get("body_hi", "")),
        }
    except Exception as e:
        print("Notice draft failed:", repr(e))
        raise HTTPException(
            status_code=502,
            detail="The AI could not draft the notice right now. You can write it yourself.",
        )