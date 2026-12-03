"""Predicts how likely a resident is to pay maintenance late."""
import os

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/dues", tags=["dues"])

MODEL_PATH = "models/late_payment.joblib"
FEATURES = [
    "months_as_resident",
    "avg_delay_days",
    "late_in_last_3",
    "is_tenant",
    "amount",
    "has_autopay",
]

_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail="Model not trained yet. Run: python train_predictor.py",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class PaymentHistory(BaseModel):
    months_as_resident: int = Field(ge=0, le=600, description="How long they have lived here")
    avg_delay_days: float = Field(ge=0, le=60, description="Average days paid after the due date")
    late_in_last_3: int = Field(ge=0, le=3, description="How many of the last 3 payments were late")
    is_tenant: int = Field(ge=0, le=1, description="1 = tenant, 0 = owner")
    amount: float = Field(gt=0, description="Monthly maintenance amount")
    has_autopay: int = Field(ge=0, le=1, description="1 = auto-pay set up")


ACTIONS = {
    "high": "Send a reminder 5 days before the due date and another 1 day after. Secretary may call personally.",
    "medium": "Send a reminder 3 days before the due date.",
    "low": "A standard reminder on the due date is enough.",
}


@router.post("/risk")
def late_payment_risk(history: PaymentHistory):
    model = get_model()
    row = pd.DataFrame([history.model_dump()])[FEATURES]
    probability = float(model.predict_proba(row)[0][1])
    level = "high" if probability >= 0.6 else "medium" if probability >= 0.3 else "low"
    return {
        "late_payment_probability": round(probability, 2),
        "risk_level": level,
        "suggested_action": ACTIONS[level],
    }