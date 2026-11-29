import pytest

from healthtrack.predictor import normalize_symptom, select_predictions


def test_select_predictions_refuses_weak_and_close_calls():
    none, reason = select_predictions(["Asthma", "Common cold"], [0.22, 0.18])
    assert none == []
    assert reason == "low_confidence"

    none, reason = select_predictions(["Asthma", "Acute bronchitis", "Common cold"], [0.46, 0.41, 0.13])
    assert none == []
    assert reason == "ambiguous"

    chosen, reason = select_predictions(["Migraine", "Sinusitis", "Influenza"], [0.81, 0.11, 0.08])
    assert reason is None
    assert chosen[0] == ("Migraine", 0.81)


def test_normalize_symptom_maps_everyday_words(trained_bundle):
    synonyms = trained_bundle["predictor"].synonyms
    assert normalize_symptom("Painful Urination", synonyms) == "burning urination"
    assert normalize_symptom("post-nasal drip", synonyms) == "postnasal drip"
    assert normalize_symptom("zigzag elbow", synonyms) == "zigzag elbow"


def test_distinctive_symptoms_rank_the_matching_condition(trained_bundle):
    predictor = trained_bundle["predictor"]
    urinary = predictor.predict(["burning urination", "frequent urination", "pelvic pain"])
    assert urinary.status == "ok"
    assert urinary.predictions[0].condition == "Urinary tract infection"
    assert urinary.predictions[0].confidence >= 0.5

    allergy = predictor.predict(["itchy eyes", "watery eyes", "sneezing", "runny nose"])
    assert allergy.status == "ok"
    assert allergy.predictions[0].condition == "Allergic rhinitis"

    migraine = predictor.predict([
        "light sensitivity",
        "sound sensitivity",
        "visual disturbances",
        "nausea",
        "headache",
    ])
    assert migraine.status == "ok"
    assert migraine.predictions[0].condition == "Migraine"


def test_synonyms_are_recognized(trained_bundle):
    outcome = trained_bundle["predictor"].predict(["painful urination", "peeing a lot"])
    assert "burning urination" in outcome.recognized_symptoms
    assert "frequent urination" in outcome.recognized_symptoms
    assert outcome.predictions[0].condition == "Urinary tract infection"


def test_unknown_symptoms_do_not_crash(trained_bundle):
    outcome = trained_bundle["predictor"].predict(["zigzag elbow", "purple toenail"])
    assert outcome.status == "no_prediction"
    assert outcome.reason == "none_recognized"
    assert outcome.predictions == []
    assert outcome.unrecognized_symptoms == ["zigzag elbow", "purple toenail"]


def test_shared_pair_can_be_too_weak_to_call(trained_bundle):
    outcome = trained_bundle["predictor"].predict(["cough", "fatigue"])
    assert outcome.status == "no_prediction"
    assert outcome.predictions == []


def test_single_shared_symptom_is_not_a_guess(trained_bundle):
    predictor = trained_bundle["predictor"]
    symptom = sorted(predictor.nonspecific_symptoms)[0]
    outcome = predictor.predict([symptom])
    assert outcome.status == "no_prediction"
    assert outcome.reason == "nonspecific"
    assert outcome.predictions == []


def test_chest_pain_adds_a_safety_note(trained_bundle):
    outcome = trained_bundle["predictor"].predict(["heartburn", "chest pain", "regurgitation"])
    assert any("Chest pain" in note for note in outcome.safety_notes)


def test_empty_input_is_rejected(trained_bundle):
    with pytest.raises(ValueError):
        trained_bundle["predictor"].predict([" ", ""])
