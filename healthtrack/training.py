"""Train the demo symptom model.

Each row is a synthetic case: a binary vector of symptoms and one condition
label. Profiles in vocabulary.py say which symptoms belong with a condition.
A case keeps a random subset of that list and sometimes picks up an unrelated
symptom, so the classes overlap a little.

Multinomial logistic regression fits this table on purpose. The features are
sparse and binary, the label is one condition, and predict_proba is a score
the app can threshold. A neural network would add training machinery without
making invented data more trustworthy.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from healthtrack.vocabulary import (
    CONDITION_NOTES,
    PROFILES,
    RED_FLAGS,
    build_synonyms,
    feature_names,
    nonspecific_symptoms,
)

SEED = 42
N_PER_CLASS = 80
TEST_SIZE = 0.25
MIN_SIGNATURE_FRACTION = 0.5
DOUBLE_NOISE_RATE = 0.10
SINGLE_NOISE_RATE = 0.35

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "symptom_model.joblib"
DEFAULT_CSV_PATH = ROOT_DIR / "data" / "symptom_condition_cases.csv"
DEFAULT_EVALUATION_PATH = ROOT_DIR / "artifacts" / "evaluation.json"


def generate_cases(
    rng: np.random.Generator,
    profiles: dict[str, list[str]],
    symptoms: list[str],
    n_per_class: int = N_PER_CLASS,
) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for condition, signature in profiles.items():
        signature = list(signature)
        pool = [symptom for symptom in symptoms if symptom not in signature]
        for _ in range(n_per_class):
            present = set(_sample_signature(rng, signature))
            present.update(_sample_noise(rng, pool))
            row: dict[str, object] = {symptom: int(symptom in present) for symptom in symptoms}
            row["condition"] = condition
            cases.append(row)
    order = rng.permutation(len(cases))
    return [cases[int(index)] for index in order]


def train_and_save(
    model_path: Path = DEFAULT_MODEL_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
    evaluation_path: Path = DEFAULT_EVALUATION_PATH,
) -> dict[str, object]:
    symptoms = feature_names(PROFILES)
    rng = np.random.default_rng(SEED)
    cases = generate_cases(rng, PROFILES, symptoms)
    _write_cases(csv_path, symptoms, cases)

    features = np.array([[int(case[symptom]) for symptom in symptoms] for case in cases])
    labels = np.array([str(case["condition"]) for case in cases])
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=labels,
    )

    model = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    evaluation = _evaluate(model, symptoms, y_test, predicted, len(cases), len(y_train))
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "symptoms": symptoms,
            "synonyms": build_synonyms(PROFILES),
            "nonspecific_symptoms": sorted(nonspecific_symptoms(PROFILES)),
            "condition_notes": CONDITION_NOTES,
            "red_flags": RED_FLAGS,
            "evaluation": evaluation,
            "trained_at": trained_at,
        },
        model_path,
    )
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.write_text(json.dumps({**evaluation, "trained_at": trained_at}, indent=2) + "\n")
    return {**evaluation, "trained_at": trained_at, "model_path": str(model_path)}


def _sample_signature(rng: np.random.Generator, signature: list[str]) -> list[str]:
    keep = max(2, int(np.ceil(len(signature) * MIN_SIGNATURE_FRACTION)))
    if keep >= len(signature):
        return list(signature)
    count = int(rng.integers(keep, len(signature) + 1))
    picked = rng.choice(signature, size=count, replace=False)
    return [str(symptom) for symptom in np.atleast_1d(picked)]


def _sample_noise(rng: np.random.Generator, pool: list[str]) -> list[str]:
    if not pool:
        return []
    roll = float(rng.random())
    if roll < DOUBLE_NOISE_RATE and len(pool) >= 2:
        picked = rng.choice(pool, size=2, replace=False)
        return [str(symptom) for symptom in np.atleast_1d(picked)]
    if roll < DOUBLE_NOISE_RATE + SINGLE_NOISE_RATE:
        return [str(rng.choice(pool))]
    return []


def _write_cases(path: Path, symptoms: list[str], cases: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*symptoms, "condition"])
        writer.writeheader()
        writer.writerows(cases)


def _evaluate(model, symptoms: list[str], y_test, predicted, samples: int, training_samples: int) -> dict[str, object]:
    labels = [str(label) for label in model.classes_]
    report = classification_report(
        y_test,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predicted, labels=labels)
    confusions = []
    for actual_index, actual in enumerate(labels):
        for predicted_index, guess in enumerate(labels):
            count = int(matrix[actual_index, predicted_index])
            if actual_index != predicted_index and count:
                confusions.append({"actual": actual, "predicted": guess, "count": count})
    confusions.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))

    top_symptoms = []
    for class_index, condition in enumerate(labels):
        coefficients = model.coef_[class_index]
        best = np.argsort(coefficients)[-5:][::-1]
        top_symptoms.append(
            {
                "condition": condition,
                "symptoms": [
                    {"name": symptoms[int(index)], "coefficient": round(float(coefficients[int(index)]), 4)}
                    for index in best
                ],
            }
        )

    per_class = []
    for condition in labels:
        metrics = report[condition]
        per_class.append(
            {
                "condition": condition,
                "precision": round(float(metrics["precision"]), 4),
                "recall": round(float(metrics["recall"]), 4),
                "f1": round(float(metrics["f1-score"]), 4),
                "support": int(metrics["support"]),
            }
        )

    return {
        "algorithm": "logistic_regression",
        "solver": "lbfgs",
        "seed": SEED,
        "samples": samples,
        "training_samples": training_samples,
        "test_samples": int(len(y_test)),
        "symptom_count": len(symptoms),
        "condition_count": len(labels),
        "test_size": TEST_SIZE,
        "n_per_class": N_PER_CLASS,
        "test_accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "test_macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "per_class": per_class,
        "top_confusions": confusions[:5],
        "top_symptoms": top_symptoms,
        "sampling": (
            "Each synthetic case keeps at least half of its condition profile "
            f"(minimum two symptoms). About {int(SINGLE_NOISE_RATE * 100)}% add one "
            f"unrelated symptom and about {int(DOUBLE_NOISE_RATE * 100)}% add two."
        ),
        "limitation": (
            "Scores are from a held-out slice of the synthetic dataset. "
            "They do not measure how the model would do with real patients."
        ),
    }


def main() -> None:
    summary = train_and_save()
    print(f"Saved model to {summary['model_path']}")
    print(f"Cases: {summary['samples']}")
    print(f"Held-out accuracy: {summary['test_accuracy']:.3f}")
    print(f"Held-out macro F1: {summary['test_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
