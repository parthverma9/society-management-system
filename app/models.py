from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text

from .database import Base


class Complaint(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, index=True)
    flat_no = Column(String, nullable=False)
    text = Column(Text, nullable=False)

    # Filled in by the AI triage (or the keyword fallback)
    category = Column(String, nullable=False)
    priority = Column(String, nullable=False)
    summary_en = Column(Text)
    language = Column(String)
    needs_immediate_attention = Column(Boolean, default=False)
    triage_source = Column(String)  # "llm" or "fallback"

    # Workflow fields
    status = Column(String, default="open")  # open, assigned, in_progress, resolved, closed
    admin_override_category = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Duplicate detection
    embedding = Column(Text, nullable=True)       # the complaint's vector, stored as JSON
    duplicate_of = Column(Integer, nullable=True)  # id of the main complaint, if this is a repeat
    report_count = Column(Integer, default=1)      # on a main complaint: how many residents reported it



class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    phone = Column(String, unique=True, nullable=False, index=True)  # 10 digits
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)  # admin, resident, guard
    flat_no = Column(String, nullable=True)  # residents only, e.g. "A-101"
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Notice(Base):
    __tablename__ = "notices"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    body = Column(Text, nullable=False)
    is_urgent = Column(Boolean, default=False)
    created_by = Column(Integer, nullable=True)  # user id of the admin
    created_at = Column(DateTime, default=datetime.utcnow)