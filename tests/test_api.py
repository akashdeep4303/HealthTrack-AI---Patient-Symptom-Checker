def test_pages_render(client):
    home = client.get("/")
    assert home.status_code == 200
    assert "Add at least one symptom" in home.text
    assert "Not a diagnosis" in home.text
    assert 'id="symptom-form"' in home.text

    results = client.get("/results")
    assert results.status_code == 200
    assert 'id="saved-list"' in results.text


def test_empty_symptoms_are_rejected(client):
    for payload in ({"symptoms": []}, {"symptoms": [" ", ""]}, {}):
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 422
        assert response.json()["detail"] == "Enter at least one symptom."


def test_too_many_or_too_long_symptoms_are_rejected(client):
    too_many = client.post("/api/predict", json={"symptoms": [f"symptom {i}" for i in range(21)]})
    assert too_many.status_code == 422
    assert isinstance(too_many.json()["detail"], str)

    too_long = client.post("/api/predict", json={"symptoms": ["a" * 81]})
    assert too_long.status_code == 422
    assert "80" in too_long.json()["detail"]


def test_prediction_and_unknown_symptoms(client):
    matched = client.post(
        "/api/predict",
        json={"symptoms": ["itchy eyes", "sneezing", "runny nose", "watery eyes"]},
    )
    assert matched.status_code == 200
    body = matched.json()
    assert body["status"] == "ok"
    assert body["predictions"][0]["condition"] == "Allergic rhinitis"
    assert 0 < body["predictions"][0]["confidence"] <= 1

    unknown = client.post("/api/predict", json={"symptoms": ["zigzag elbow"]})
    assert unknown.status_code == 200
    refused = unknown.json()
    assert refused["status"] == "no_prediction"
    assert refused["predictions"] == []
    assert "No prediction" in refused["message"]


def test_prediction_failure_is_a_clean_error(client):
    def explode(_symptoms):
        raise RuntimeError("internal weight file /secret/model")

    client.app.state.predictor.predict = explode
    response = client.post("/api/predict", json={"symptoms": ["cough", "fever"]})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "could not produce a prediction" in detail
    assert "secret" not in detail


def test_save_list_and_reopen(client):
    prediction = client.post(
        "/api/predict",
        json={"symptoms": ["burning urination", "frequent urination", "pelvic pain"]},
    ).json()
    saved = client.post("/api/results", json=prediction)
    assert saved.status_code == 201
    record_id = saved.json()["id"]

    listing = client.get("/api/results")
    assert listing.status_code == 200
    assert listing.json()["results"][0]["id"] == record_id

    loaded = client.get(f"/api/results/{record_id}")
    assert loaded.status_code == 200
    assert loaded.json()["result"]["predictions"][0]["condition"] == "Urinary tract infection"

    assert client.get("/api/results/not-a-uuid").status_code == 400
    assert client.get("/api/results/11111111-1111-1111-1111-111111111111").status_code == 404


def test_model_info_exposes_held_out_scores(client):
    response = client.get("/api/model")
    assert response.status_code == 200
    body = response.json()
    assert body["data"] == "synthetic"
    assert 0.75 <= body["test_accuracy"] <= 1
    assert "real patients" in body["limitation"]
