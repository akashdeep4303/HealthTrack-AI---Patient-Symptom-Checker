import pytest
from fastapi.testclient import TestClient

from healthtrack.main import create_app
from healthtrack.predictor import SymptomPredictor
from healthtrack.training import train_and_save


@pytest.fixture(scope="session")
def trained_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    model_path = root / "model.joblib"
    csv_path = root / "cases.csv"
    evaluation = train_and_save(model_path, csv_path, root / "evaluation.json")
    return {
        "model_path": model_path,
        "csv_path": csv_path,
        "evaluation": evaluation,
        "predictor": SymptomPredictor.load(model_path),
    }


@pytest.fixture
def client(trained_bundle, tmp_path):
    application = create_app(
        model_path=trained_bundle["model_path"],
        saved_dir=tmp_path / "saved",
        auto_train=False,
    )
    return TestClient(application)
