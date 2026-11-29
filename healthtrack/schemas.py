"""Request bodies for prediction and saving a result."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _clean_symptoms(values: list[str]) -> list[str]:
    cleaned = []
    for value in values:
        text = value.strip()
        if not text:
            continue
        if len(text) > 80:
            raise ValueError("Each symptom must be 80 characters or fewer.")
        cleaned.append(text)
    if not cleaned:
        raise ValueError("Enter at least one symptom.")
    return cleaned


class PredictRequest(BaseModel):
    symptoms: list[str] = Field(min_length=1, max_length=20)

    @field_validator("symptoms")
    @classmethod
    def require_symptom(cls, values: list[str]) -> list[str]:
        return _clean_symptoms(values)


class PredictionItem(BaseModel):
    condition: str = Field(min_length=1, max_length=80)
    confidence: float = Field(ge=0, le=1)
    note: str = Field(default="", max_length=400)


class SymptomCheck(BaseModel):
    status: Literal["ok", "no_prediction"]
    reason: str | None = Field(default=None, max_length=40)
    message: str = Field(min_length=1, max_length=500)
    predictions: list[PredictionItem] = Field(default_factory=list, max_length=5)
    recognized_symptoms: list[str] = Field(default_factory=list, max_length=20)
    unrecognized_symptoms: list[str] = Field(default_factory=list, max_length=20)
    submitted_symptoms: list[str] = Field(min_length=1, max_length=20)
    safety_notes: list[str] = Field(default_factory=list, max_length=10)
    disclaimer: str = Field(min_length=1, max_length=800)

    @field_validator("submitted_symptoms", "recognized_symptoms", "unrecognized_symptoms")
    @classmethod
    def short_symptoms(cls, values: list[str]) -> list[str]:
        cleaned = []
        for value in values:
            text = value.strip()
            if not text:
                continue
            if len(text) > 80:
                raise ValueError("Each symptom must be 80 characters or fewer.")
            cleaned.append(text)
        return cleaned

    @model_validator(mode="after")
    def require_submitted_symptom(self) -> "SymptomCheck":
        if not self.submitted_symptoms:
            raise ValueError("Enter at least one symptom.")
        return self
