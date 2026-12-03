from dotenv import load_dotenv

load_dotenv()

import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, computed_field
from sqlalchemy.orm import Session

from . import models
from .auth import (
    auth_router,
    ensure_admin,
    get_current_user,
    normalize_flat,
    require_role,
    users_router,
)
from .complaint_triage import (
    Category,
    ComplaintIn,
    fallback_triage,
    triage_with_llm,
    who_to_contact,
)
from .database import Base, engine, get_db
from .duplicates import embed, find_duplicate
from .notices import router as notices_router
from .predictor import router as dues_router
from .rag import router as chat_router
from .web import router as web_router

# Creates the tables in society.db if they don't exist yet
Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_admin()  # makes the first admin account from ADMIN_PHONE in .env
    # Load the embedding model at startup so the first request isn't slow
    try:
        embed("warm up")
        print("Embedding model ready")
    except Exception as e:
        print("Embedding model failed to load (duplicate detection disabled):", repr(e))
    yield


app = FastAPI(title="Society App", lifespan=lifespan)

# Who may use what:
#   login, notices ........ see auth.py and notices.py
#   /chat ................. any logged-in user
#   /dues ................. admin only
app.include_router(auth_router)
app.include_router(users_router)
app.include_router(notices_router)
app.include_router(chat_router, dependencies=[Depends(get_current_user)])
app.include_router(dues_router, dependencies=[Depends(require_role("admin"))])
app.include_router(web_router)

Status = Literal["open", "assigned", "in_progress", "resolved", "closed"]


class ComplaintOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    flat_no: str
    text: str
    category: str
    priority: str
    summary_en: Optional[str] = None
    language: Optional[str] = None
    needs_immediate_attention: bool
    triage_source: Optional[str] = None
    status: str
    admin_override_category: Optional[str] = None
    created_at: datetime
    duplicate_of: Optional[int] = None
    report_count: Optional[int] = 1

    @computed_field
    @property
    def contact(self) -> List[str]:
        """Who should be called for this complaint (the admin's category wins if set)."""
        return who_to_contact(self.admin_override_category or self.category)


class ComplaintUpdate(BaseModel):
    status: Optional[Status] = None
    admin_override_category: Optional[Category] = None


@app.post("/complaints", response_model=ComplaintOut)
def create_complaint(
    data: ComplaintIn,
    db: Session = Depends(get_db),
    user: models.User = Depends(require_role("resident", "admin")),
):
    """Triage with AI (or fallback), check for duplicates, then save."""
    # A resident always reports for their own flat. An admin can type any flat.
    if user.role == "resident":
        flat_no = normalize_flat(user.flat_no)
    else:
        flat_no = normalize_flat(data.flat_no)
    if not flat_no:
        raise HTTPException(status_code=400, detail="Please enter a flat number.")

    try:
        result = triage_with_llm(data.text)
    except Exception as e:
        print("LLM triage failed:", repr(e))
        result = fallback_triage(data.text)

    # Duplicate detection
    vector, parent, score = None, None, 0.0
    try:
        # Embed the English summary (not the raw text) so Hindi/Hinglish
        # complaints are compared in the same language as English ones.
        vector = embed(result.summary_en or data.text)
        parent, score = find_duplicate(db, vector, result.category.value, flat_no)
    except Exception as e:
        print("Duplicate check failed:", repr(e))

    complaint = models.Complaint(
        flat_no=flat_no,
        text=data.text,
        category=result.category.value,
        priority=result.priority.value,
        summary_en=result.summary_en,
        language=result.language,
        needs_immediate_attention=result.needs_immediate_attention,
        triage_source=result.source,
        embedding=json.dumps(vector) if vector else None,
        duplicate_of=parent.id if parent else None,
    )
    if parent:
        parent.report_count = (parent.report_count or 1) + 1
        print(f"Duplicate of #{parent.id} (similarity {score:.2f})")

    db.add(complaint)
    db.commit()
    db.refresh(complaint)
    return complaint


@app.get("/complaints", response_model=List[ComplaintOut])
def list_complaints(
    status: Optional[Status] = None,
    category: Optional[str] = None,
    include_duplicates: bool = False,
    db: Session = Depends(get_db),
    user: models.User = Depends(require_role("resident", "admin")),
):
    query = db.query(models.Complaint)
    if user.role == "resident":
        # Residents only see complaints from their own flat
        query = query.filter(models.Complaint.flat_no == normalize_flat(user.flat_no))
    elif not include_duplicates:
        query = query.filter(models.Complaint.duplicate_of.is_(None))
    if status:
        query = query.filter(models.Complaint.status == status)
    if category:
        query = query.filter(models.Complaint.category == category)
    return query.order_by(models.Complaint.created_at.desc()).all()


@app.get("/complaints/{complaint_id}", response_model=ComplaintOut)
def get_complaint(
    complaint_id: int,
    db: Session = Depends(get_db),
    user: models.User = Depends(require_role("resident", "admin")),
):
    complaint = db.get(models.Complaint, complaint_id)
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if user.role == "resident" and complaint.flat_no != normalize_flat(user.flat_no):
        raise HTTPException(status_code=404, detail="Complaint not found")  # don't reveal it exists
    return complaint


@app.get("/complaints/{complaint_id}/duplicates", response_model=List[ComplaintOut])
def get_duplicates(
    complaint_id: int,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    """All the repeat reports linked to one main complaint."""
    if not db.get(models.Complaint, complaint_id):
        raise HTTPException(status_code=404, detail="Complaint not found")
    return (
        db.query(models.Complaint)
        .filter(models.Complaint.duplicate_of == complaint_id)
        .order_by(models.Complaint.created_at)
        .all()
    )


@app.patch("/complaints/{complaint_id}", response_model=ComplaintOut)
def update_complaint(
    complaint_id: int,
    changes: ComplaintUpdate,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    """Admin changes the status or corrects the AI's category."""
    complaint = db.get(models.Complaint, complaint_id)
    if not complaint:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if changes.status:
        complaint.status = changes.status
        # Repeat reports follow the status of their main complaint
        db.query(models.Complaint).filter(
            models.Complaint.duplicate_of == complaint_id
        ).update({"status": changes.status})
    if changes.admin_override_category:
        complaint.admin_override_category = changes.admin_override_category.value
    db.commit()
    db.refresh(complaint)
    return complaint