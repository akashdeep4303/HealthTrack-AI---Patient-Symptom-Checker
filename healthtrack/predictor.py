"""Turn symptom text into condition suggestions.

The model only understands symptoms from the training vocabulary. Other
wording is reported back and left out of the feature vector. The service
refuses to guess when nothing is recognized, when the only recognized symptom
is shared by many conditions, or when the top probabilities are too small or
too close to separate.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np

from healthtrack.vocabulary import DISCLAIMER

MIN_CONFIDENCE = 0.40
MIN_MARGIN = 0.08
DISPLAY_FLOOR = 0.08
TOP_K = 3

BUNDLE_KEYS = (
    "model",
    "symptoms",
    "synonyms",
    "nonspecific_symptoms",
    "condition_notes",
    "red_flags",
    "evaluation",
    "trained_at",
)

OK_MESSAGE = (
    "These conditions are the closest matches in the demo model. "
    "The percentage is the model's estimated probability, not a clinical certainty."
)


@dataclass
class ConditionScore:
    condition: str
    confidence: float
    note: str


@dataclass
class PredictionOutcome:
    status: str
    reason: str | None
    message: str
    predictions: list[ConditionScore]
    recognized_symptoms: list[str]
    unrecognized_symptoms: list[str]
    submitted_symptoms: list[str]
    safety_notes: list[str]
    disclaimer: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class SymptomPredictor:
    def __init__(self, bundle: dict[str, object]) -> None:
        missing = [key for key in BUNDLE_KEYS if key not in bundle]
        if missing:
            raise ValueError(f"Model file is missing: {', '.join(missing)}")
        self.model = bundle["model"]
        self.symptoms = [str(symptom) for symptom in bundle["symptoms"]]
        self.symptom_index = {symptom: index for index, symptom in enumerate(self.symptoms)}
        self.synonyms = {str(key): str(value) for key, value in dict(bundle["synonyms"]).items()}
        self.nonspecific_symptoms = {str(symptom) for symptom in bundle["nonspecific_symptoms"]}
        self.condition_notes = {str(key): str(value) for key, value in dict(bundle["condition_notes"]).items()}
        self.red_flags = {str(key): str(value) for key, value in dict(bundle["red_flags"]).items()}
        self.evaluation = dict(bundle["evaluation"])
        self.trained_at = str(bundle["trained_at"])

    @classmethod
    def load(cls, path: Path) -> "SymptomPredictor":
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        return cls(joblib.load(path))

    def predict(self, symptoms: list[str]) -> PredictionOutcome:
        submitted = [symptom.strip() for symptom in symptoms if symptom and symptom.strip()]
        if not submitted:
            raise ValueError("Enter at least one symptom.")

        recognized: list[str] = []
        unrecognized: list[str] = []
        for symptom in submitted:
            canonical = normalize_symptom(symptom, self.synonyms)
            if canonical in self.symptom_index:
                if canonical not in recognized:
                    recognized.append(canonical)
            elif symptom.strip() not in unrecognized:
                unrecognized.append(symptom.strip())

        safety_notes = [self.red_flags[symptom] for symptom in recognized if symptom in self.red_flags]
        base = {
            "recognized_symptoms": recognized,
            "unrecognized_symptoms": unrecognized,
            "submitted_symptoms": submitted,
            "safety_notes": safety_notes,
            "disclaimer": DISCLAIMER,
        }

        if not recognized:
            return _outcome(
                status="no_prediction",
                reason="none_recognized",
                message=(
                    "No prediction could be made because none of those symptoms are in "
                    "the demo vocabulary. Try words such as fever, cough, headache, "
                    "itchy eyes, or burning urination."
                ),
                predictions=[],
                **base,
            )

        if len(recognized) == 1 and recognized[0] in self.nonspecific_symptoms:
            symptom = recognized[0]
            return _outcome(
                status="no_prediction",
                reason="nonspecific",
                message=(
                    f"No prediction could be made. {symptom.capitalize()} shows up in "
                    "several conditions in this demo, so the model will not guess from "
                    "that symptom alone. Add at least one more symptom."
                ),
                predictions=[],
                **base,
            )

        vector = np.zeros((1, len(self.symptoms)), dtype=float)
        for symptom in recognized:
            vector[0, self.symptom_index[symptom]] = 1.0
        probabilities = self.model.predict_proba(vector)[0]
        chosen, reason = select_predictions(self.model.classes_, probabilities)
        if reason == "low_confidence":
            message = (
                "No prediction could be made. The model's probabilities were too low "
                "to suggest a condition from these symptoms."
            )
        elif reason == "ambiguous":
            message = (
                "No prediction could be made. The leading conditions were too close "
                "for a reliable suggestion. Add a more specific symptom and try again."
            )
        else:
            message = OK_MESSAGE

        predictions = [
            ConditionScore(
                condition=condition,
                confidence=confidence,
                note=self.condition_notes.get(
                    condition,
                    "This condition appears in the synthetic training set.",
                ),
            )
            for condition, confidence in chosen
        ]
        return _outcome(
            status="ok" if predictions else "no_prediction",
            reason=reason,
            message=message,
            predictions=predictions,
            **base,
        )


def select_predictions(classes, probabilities, *, min_confidence: float = MIN_CONFIDENCE, min_margin: float = MIN_MARGIN, top_k: int = TOP_K) -> tuple[list[tuple[str, float]], str | None]:
    """Pick the conditions worth showing, or a reason to show none.

    `min_confidence` drops a top result that is still mostly uncertainty.
    `min_margin` drops a result when the runner-up is too close to call.
    """
    labels = [str(label) for label in classes]
    scores = [float(score) for score in probabilities]
    if len(labels) != len(scores) or not labels:
        raise ValueError("Probability vector does not match the model classes.")

    pairs = sorted(zip(labels, scores), key=lambda item: (-item[1], item[0]))
    if pairs[0][1] < min_confidence:
        return [], "low_confidence"
    if len(pairs) > 1 and pairs[0][1] - pairs[1][1] < min_margin:
        return [], "ambiguous"

    visible = [(label, round(score, 4)) for label, score in pairs if score >= DISPLAY_FLOOR][:top_k]
    if not visible:
        return [], "low_confidence"
    return visible, None


def normalize_symptom(raw: str, synonyms: dict[str, str]) -> str:
    text = raw.strip().lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return synonyms.get(text, text)


def _outcome(*, status: str, reason: str | None, message: str, predictions: list[ConditionScore], recognized_symptoms: list[str], unrecognized_symptoms: list[str], submitted_symptoms: list[str], safety_notes: list[str], disclaimer: str) -> PredictionOutcome:
    return PredictionOutcome(
        status=status,
        reason=reason,
        message=message,
        predictions=predictions,
        recognized_symptoms=recognized_symptoms,
        unrecognized_symptoms=unrecognized_symptoms,
        submitted_symptoms=submitted_symptoms,
        safety_notes=safety_notes,
        disclaimer=disclaimer,
    )
