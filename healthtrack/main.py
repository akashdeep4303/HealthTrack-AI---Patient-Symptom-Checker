"""HTTP application for the symptom checker."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from healthtrack.predictor import SymptomPredictor
from healthtrack.schemas import PredictRequest, SymptomCheck
from healthtrack.storage import ResultStore, StorageError
from healthtrack.training import DEFAULT_CSV_PATH, DEFAULT_MODEL_PATH, train_and_save
from healthtrack.vocabulary import DISCLAIMER

logger = logging.getLogger("healthtrack")

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
DEFAULT_SAVED_DIR = ROOT_DIR / "data" / "saved"
templates = Jinja2Templates(directory=PACKAGE_DIR / "templates")


def create_app(
    model_path: Path | None = None,
    saved_dir: Path | None = None,
    *,
    auto_train: bool = True,
) -> FastAPI:
    model_file = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    store = ResultStore(Path(saved_dir) if saved_dir else DEFAULT_SAVED_DIR)
    if auto_train and not model_file.is_file():
        train_and_save(model_file, DEFAULT_CSV_PATH)
    predictor = SymptomPredictor.load(model_file)

    app = FastAPI(title="HealthTrack AI", version="1.0.0")
    app.state.predictor = predictor
    app.state.store = store

    @app.exception_handler(RequestValidationError)
    async def handle_validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": validation_message(exc)})

    @app.get("/")
    def home(request: Request):
        return templates.TemplateResponse(
            request,
            "index.html",
            {"disclaimer": DISCLAIMER},
        )

    @app.get("/results")
    def results(request: Request):
        return templates.TemplateResponse(
            request,
            "results.html",
            {"disclaimer": DISCLAIMER},
        )

    @app.get("/api/symptoms")
    def list_symptoms() -> dict[str, object]:
        return {"symptoms": predictor.symptoms}

    @app.get("/api/model")
    def model_info() -> dict[str, object]:
        evaluation = predictor.evaluation
        return {
            "algorithm": "Multinomial logistic regression",
            "data": "synthetic",
            "samples": evaluation.get("samples"),
            "symptom_count": evaluation.get("symptom_count"),
            "condition_count": evaluation.get("condition_count"),
            "test_accuracy": evaluation.get("test_accuracy"),
            "test_macro_f1": evaluation.get("test_macro_f1"),
            "trained_at": predictor.trained_at,
            "limitation": evaluation.get("limitation"),
            "disclaimer": DISCLAIMER,
        }

    @app.post("/api/predict")
    def predict(body: PredictRequest) -> dict[str, object]:
        try:
            outcome = predictor.predict(body.symptoms)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(
                status_code=503,
                detail="The model could not produce a prediction. Please try again.",
            ) from exc
        return outcome.to_dict()

    @app.post("/api/results", status_code=201)
    def save_result(body: SymptomCheck) -> dict[str, object]:
        try:
            return store.save(body.model_dump())
        except OSError as exc:
            logger.exception("Could not save result")
            raise HTTPException(status_code=500, detail="The result could not be saved.") from exc

    @app.get("/api/results")
    def list_results() -> dict[str, object]:
        return {"results": store.list_results()}

    @app.get("/api/results/{record_id}")
    def read_result(record_id: str) -> dict[str, object]:
        try:
            return store.get(record_id)
        except StorageError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")
    return app


def validation_message(exc: RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "Check the symptoms and try again."
    message = str(errors[0].get("msg", "Check the symptoms and try again."))
    prefix = "Value error, "
    if message.startswith(prefix):
        message = message[len(prefix) :]
    lowered = message.lower()
    if "80 characters" in lowered:
        return message
    if "at most 20" in lowered:
        return "Enter at most 20 symptoms."
    location = [str(part) for part in errors[0].get("loc", ())]
    about_symptoms = "symptoms" in location or "submitted_symptoms" in location
    if about_symptoms and ("at least" in lowered or "field required" in lowered):
        return "Enter at least one symptom."
    return message
