"""Login with phone number + OTP, user roles, and user management."""
import hashlib
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import List, Literal, Optional

import jwt
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from . import models
from .database import SessionLocal, get_db

# Secret used to sign login tokens. Set JWT_SECRET in .env so logins survive a restart.
SECRET_KEY = os.getenv("JWT_SECRET") or secrets.token_urlsafe(32)
ALGORITHM = "HS256"
TOKEN_HOURS = 8
OTP_MINUTES = 5
OTP_RESEND_SECONDS = 30
MAX_OTP_ATTEMPTS = 5
# DEV_MODE=true shows the OTP on screen so you can test without an SMS service.
# Never use it for a real deployment.
DEV_MODE = os.getenv("DEV_MODE", "false").lower() == "true"

Role = Literal["admin", "resident", "guard"]
bearer = HTTPBearer(auto_error=False)

_otps = {}          # phone -> {"hash", "expires", "attempts"}
_last_request = {}  # phone -> time of the last OTP request


# ---------- small helpers ----------
def normalize_phone(raw: str) -> str:
    """'+91 98765-43210' -> '9876543210'"""
    digits = "".join(ch for ch in raw if ch.isdigit())
    return digits[-10:]


def normalize_flat(raw: str) -> str:
    return (raw or "").strip().upper()


def _hash_otp(phone: str, otp: str) -> str:
    return hashlib.sha256(f"{SECRET_KEY}:{phone}:{otp}".encode()).hexdigest()


def send_sms(phone: str, message: str) -> None:
    """Prints the message. Replace with a real SMS service (MSG91, Twilio) when you deploy."""
    print(f"[SMS to {phone}] {message}")


# ---------- who is logged in? ----------
def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
    db: Session = Depends(get_db),
):
    if credentials is None:
        raise HTTPException(status_code=401, detail="Please log in.")
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Your login has expired. Please log in again.")
    user = db.get(models.User, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Your login is no longer valid.")
    return user


def require_role(*roles: str):
    """Use as: Depends(require_role("admin")) to allow only those roles."""

    def checker(user: models.User = Depends(get_current_user)):
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="You do not have permission to do this.")
        return user

    return checker


def ensure_admin() -> None:
    """Creates the first admin from ADMIN_PHONE in .env, so someone can log in."""
    phone = normalize_phone(os.getenv("ADMIN_PHONE", ""))
    if len(phone) != 10:
        print("ADMIN_PHONE is not set in .env, so nobody can log in as admin yet.")
        return
    db = SessionLocal()
    try:
        if not db.query(models.User).filter(models.User.phone == phone).first():
            db.add(models.User(phone=phone, name=os.getenv("ADMIN_NAME", "Secretary"), role="admin"))
            db.commit()
            print(f"Created the first admin account for {phone}")
    finally:
        db.close()


# ---------- schemas ----------
class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    phone: str
    name: str
    role: str
    flat_no: Optional[str] = None
    is_active: bool


class OtpRequest(BaseModel):
    phone: str


class OtpVerify(BaseModel):
    phone: str
    otp: str


class UserCreate(BaseModel):
    phone: str
    name: str
    role: Role
    flat_no: Optional[str] = None


class UserUpdate(BaseModel):
    is_active: bool


# ---------- login ----------
auth_router = APIRouter(prefix="/auth", tags=["auth"])


@auth_router.post("/request-otp")
def request_otp(body: OtpRequest, db: Session = Depends(get_db)):
    phone = normalize_phone(body.phone)
    if len(phone) != 10:
        raise HTTPException(status_code=400, detail="Enter a 10-digit phone number.")

    # Slow down repeated requests (for every number, so we don't reveal which are registered)
    if time.time() - _last_request.get(phone, 0) < OTP_RESEND_SECONDS:
        raise HTTPException(status_code=429, detail="Please wait a few seconds before asking for another OTP.")
    _last_request[phone] = time.time()

    reply = {"message": "If this number is registered, an OTP has been sent."}
    user = (
        db.query(models.User)
        .filter(models.User.phone == phone, models.User.is_active.is_(True))
        .first()
    )
    if not user:
        return reply  # same answer, so nobody can find out who lives here

    otp = f"{secrets.randbelow(10**6):06d}"
    _otps[phone] = {
        "hash": _hash_otp(phone, otp),
        "expires": time.time() + OTP_MINUTES * 60,
        "attempts": 0,
    }
    send_sms(phone, f"Your society app OTP is {otp}. It is valid for {OTP_MINUTES} minutes.")
    if DEV_MODE:
        reply["dev_otp"] = otp
    return reply


@auth_router.post("/verify-otp")
def verify_otp(body: OtpVerify, db: Session = Depends(get_db)):
    phone = normalize_phone(body.phone)
    entry = _otps.get(phone)
    if not entry or entry["expires"] < time.time():
        raise HTTPException(status_code=400, detail="That OTP has expired. Please ask for a new one.")

    entry["attempts"] += 1
    if entry["attempts"] > MAX_OTP_ATTEMPTS:
        del _otps[phone]
        raise HTTPException(status_code=429, detail="Too many wrong tries. Please ask for a new OTP.")
    if not secrets.compare_digest(entry["hash"], _hash_otp(phone, body.otp.strip())):
        raise HTTPException(status_code=400, detail="Wrong OTP. Please try again.")

    del _otps[phone]  # an OTP works only once
    user = db.query(models.User).filter(models.User.phone == phone, models.User.is_active.is_(True)).first()
    if not user:
        raise HTTPException(status_code=400, detail="This account is not active.")

    token = jwt.encode(
        {"sub": str(user.id), "role": user.role,
         "exp": datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)},
        SECRET_KEY,
        algorithm=ALGORITHM,
    )
    return {"token": token, "user": UserOut.model_validate(user)}


@auth_router.get("/me", response_model=UserOut)
def me(user: models.User = Depends(get_current_user)):
    return user


# ---------- user management (admin only) ----------
users_router = APIRouter(prefix="/users", tags=["users"])


@users_router.post("", response_model=UserOut)
def create_user(
    body: UserCreate,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    phone = normalize_phone(body.phone)
    if len(phone) != 10:
        raise HTTPException(status_code=400, detail="Enter a 10-digit phone number.")
    name = body.name.strip()
    if len(name) < 2:
        raise HTTPException(status_code=400, detail="Please enter the person's name.")
    flat_no = normalize_flat(body.flat_no or "") or None
    if body.role == "resident" and not flat_no:
        raise HTTPException(status_code=400, detail="A resident needs a flat number.")
    if db.query(models.User).filter(models.User.phone == phone).first():
        raise HTTPException(status_code=409, detail="This phone number is already registered.")

    user = models.User(phone=phone, name=name, role=body.role,
                       flat_no=flat_no if body.role == "resident" else None)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@users_router.get("", response_model=List[UserOut])
def list_users(
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    return db.query(models.User).order_by(models.User.role, models.User.name).all()


@users_router.patch("/{user_id}", response_model=UserOut)
def update_user(
    user_id: int,
    changes: UserUpdate,
    db: Session = Depends(get_db),
    admin: models.User = Depends(require_role("admin")),
):
    user = db.get(models.User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.id == admin.id and not changes.is_active:
        raise HTTPException(status_code=400, detail="You cannot deactivate your own account.")
    user.is_active = changes.is_active
    db.commit()
    db.refresh(user)
    return user