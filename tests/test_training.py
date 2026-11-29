import csv

from healthtrack.vocabulary import PROFILES


def test_training_writes_cases_and_beats_chance(trained_bundle):
    evaluation = trained_bundle["evaluation"]
    assert evaluation["samples"] == len(PROFILES) * evaluation["n_per_class"]
    assert evaluation["test_accuracy"] >= 0.75
    assert evaluation["test_macro_f1"] >= 0.75
    assert evaluation["condition_count"] == len(PROFILES)
    assert "real patients" in evaluation["limitation"]

    with trained_bundle["csv_path"].open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == evaluation["samples"]
    assert "condition" in rows[0]
    assert "cough" in rows[0]


def test_synonym_targets_are_real_symptoms():
    from healthtrack.vocabulary import build_synonyms, feature_names

    mapping = build_synonyms()
    known = set(feature_names())
    assert set(mapping.values()) <= known
    assert "painful urination" in mapping
