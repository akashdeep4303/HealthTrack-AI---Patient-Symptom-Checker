# HealthTrack AI

![HealthTrack AI symptom-checker homepage](artifacts/homepage.png)

HealthTrack AI is a fictional symptom checker. A person enters symptoms and a small model, trained only on invented cases, suggests conditions from that dataset along with its probability. It is not a diagnosis and it is not medical advice.

## Run the app

Python 3.11 or newer. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m healthtrack.train
uvicorn healthtrack.asgi:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

The server listens on localhost only. Saved checks are stored as files on the machine running the server, and there is no login, so do not expose the port on a network.

If you skip `python -m healthtrack.train`, the first launch trains the same model and writes it to `artifacts/`. The trained `.joblib` file is a build product and is not committed. `data/symptom_condition_cases.csv` and `artifacts/evaluation.json` are committed so the dataset and the last held-out scores can be read without training.

Run the tests:

```bash
pytest
```

## Use the app

1. On the symptom check, type a symptom and press Enter, or press one of the example buttons. The form will not submit until at least one symptom is listed. The same rule is enforced by the API.
2. **See possible conditions** opens the results page. Each suggestion has the model's probability and a short note about what that label means in the synthetic data.
3. **Save results** writes the check to `data/saved/`. Saved checks are listed on the results page and can be opened again.
4. Some inputs produce no suggestion. The page explains why instead of showing an error stack:
   - nothing matches the demo vocabulary (`zigzag elbow`)
   - the only symptom is shared by many conditions (`headache`, also `cough` and `fatigue` alone)
   - the probabilities are too low to call (`cough` and `fatigue` together)
5. Chest pain, shortness of breath, and wheezing add a short urgent-care note. That note is not a triage decision.

Try **Example: allergy symptoms** for a high-confidence match, **Example: one vague symptom** for a refusal, and **Example: vague pair** for a refusal after the model has actually scored the input.

## Architecture

The app is one FastAPI process. The browser talks only to that process. The model is a file on disk, loaded once at startup. Saved checks are more files on disk. Nothing here calls another service.

```mermaid
flowchart LR
  subgraph browser [Browser]
    Form[Symptom form]
    Results[Results page]
  end
  subgraph process ["FastAPI on localhost"]
    Routes["main.py routes"]
    Predictor[SymptomPredictor]
    Store[ResultStore]
  end
  Bundle[(symptom_model.joblib)]
  Saved[(data/saved)]
  Form -->|"POST /api/predict"| Routes
  Routes --> Predictor
  Predictor --> Bundle
  Results -->|"POST /api/results"| Routes
  Results -->|"GET /api/results/id"| Routes
  Routes --> Store
  Store --> Saved
```

`healthtrack/asgi.py` builds the app. If `artifacts/symptom_model.joblib` is missing, startup runs the same training path as `python -m healthtrack.train` and then loads the file. `SymptomPredictor` and `ResultStore` live on `app.state` for the life of the process.

A check crosses the browser in two steps. The form posts the symptom list, and the response is kept in `sessionStorage` under `healthtrack.lastResult`. The results page reads that value. **Save results** posts the outcome the page already has. It does not score the symptoms again. Opening a row under Saved results loads `GET /api/results/{id}` instead of the session value.

```mermaid
flowchart TD
  Type[Type a symptom or use an example] --> Local{"At least one symptom, each at most 80 characters, at most 20"}
  Local -->|no| FormError[Show the message on the form]
  Local -->|yes| Post["POST /api/predict"]
  Post --> Schema{PredictRequest accepts the body}
  Schema -->|no| Http422[HTTP 422 and a detail string]
  Schema -->|yes| Score[predictor.predict]
  Score --> Session[Store the JSON in sessionStorage]
  Session --> Page["Open /results"]
  Page --> Save{User presses Save results}
  Save -->|yes| Write["POST /api/results writes a UUID JSON file, mode 0600"]
  Save -->|no| Stay[Leave the check in the tab only]
```

Scoring itself is a short gate in front of `predict_proba`. Red-flag notes are attached from the recognized symptoms and do not change the probabilities.

```mermaid
flowchart TD
  Raw[Submitted phrases] --> Norm["Lowercase, strip punctuation, apply the synonym map"]
  Norm --> Known{Any phrase is in the 36-symptom vocabulary}
  Known -->|none| NoneRec["no_prediction: none_recognized"]
  Known -->|"only cough, fatigue, or headache"| Vague["no_prediction: nonspecific"]
  Known -->|otherwise| Vector["Binary vector, one bit per vocabulary symptom"]
  Vector --> Proba[Logistic regression predict_proba]
  Proba --> Floor{Top probability at least 0.40}
  Floor -->|no| Low["no_prediction: low_confidence"]
  Floor -->|yes| Gap{Top minus second at least 0.08}
  Gap -->|no| Close["no_prediction: ambiguous"]
  Gap -->|yes| Show["ok: up to 3 conditions at or above 0.08"]
```

Training is separate from a request. Profiles in `vocabulary.py` are the only medical content. The generator turns them into rows, the fit writes three artifacts, and the request path only reads the joblib bundle.

```mermaid
flowchart TD
  Profiles[12 invented condition profiles] --> Cases[80 cases per condition]
  Cases --> Shape[Keep at least half the profile and at least two symptoms]
  Shape --> Noise["About 35 percent add one unrelated symptom, about 10 percent add two"]
  Noise --> Split["Stratified 75/25 split, seed 42"]
  Split --> Fit["Multinomial logistic regression, lbfgs, balanced class weights"]
  Fit --> Csv[data/symptom_condition_cases.csv]
  Fit --> Joblib[artifacts/symptom_model.joblib]
  Fit --> Eval[artifacts/evaluation.json]
```

The joblib bundle carries the fitted estimator plus the vocabulary, synonym map, nonspecific symptoms, condition notes, red-flag copy, and the evaluation dict. The predictor does not import `vocabulary.py` at request time. Changing a profile or a synonym takes effect after the next train.

## Model training and evaluation

Training lives in `healthtrack/training.py`. Profiles in `healthtrack/vocabulary.py` list the symptoms written for each of 12 conditions. Nothing here comes from patient records.

The generator builds 80 cases per condition (960 rows). Each case keeps at least half of its profile, and at least two symptoms. About 35% of cases also gain one unrelated symptom, and about 10% gain two. That noise is why a few held-out cases trade places between conditions that share symptoms, such as asthma and acute bronchitis.

Features are a binary vector of 36 symptoms. The classifier is multinomial logistic regression (`lbfgs`, balanced class weights, seed 42). A 25% stratified holdout leaves 720 training rows and 240 test rows.

Latest held-out scores, also stored in `artifacts/evaluation.json`:

| Metric | Score |
| --- | --- |
| Accuracy | 0.983 |
| Macro F1 | 0.983 |

The mistakes on that split were acute bronchitis predicted as asthma (2), allergic rhinitis predicted as the common cold (1), and dehydration predicted as iron-deficiency anemia (1). Those pairs overlap on purpose.

Those numbers only describe the synthetic holdout. Real symptom checks are harder: people use different words, many diseases share symptoms, and a clinic sees a different mix of conditions than this flat 80-per-class table. A high score here is not evidence the model would help a patient.

Logistic regression is the whole model on purpose. The table is small and binary, `predict_proba` is the confidence score the page shows, and the coefficients in `evaluation.json` show which symptoms pull toward each condition. A neural net would not make invented labels more clinical.

### When the app refuses to guess

`healthtrack/predictor.py` will not return a condition in four situations:

- every submitted phrase is outside the vocabulary
- the only recognized symptom is one of `cough`, `fatigue`, or `headache` (each appears in at least four profiles)
- the top probability is under 0.40
- the gap between the top two probabilities is under 0.08

Everyday phrases such as "painful urination" or "stuffy nose" are mapped onto the vocabulary before scoring. Unrecognized phrases are ignored when something else still matches, and they are listed on the results page.

## Decisions and trade-offs

Each row is a choice the code actually makes, what that choice is good for, and what it costs.

| Decision | What it buys | What it costs |
| --- | --- | --- |
| Invented profiles, 80 cases per condition | No patient records and no protected health information. The generator is deterministic at seed 42, so the held-out score can be reproduced. | Accuracy and macro F1 describe this table only. A flat class mix hides how rare some of these conditions are in a clinic. |
| Binary bag of symptoms | One bit per vocabulary phrase matches how the form works: a symptom is present or it is not. `predict_proba` is then a number the page can show and threshold. | Severity, duration, age, and order are invisible. "Mild cough for an hour" and "cough" are the same feature. |
| Multinomial logistic regression | The table is small and binary. Coefficients in `evaluation.json` show which symptoms pull toward each label. Training is one scikit-learn fit, and the tests can retrain in a temp directory. | The model cannot represent interactions beyond what a linear score captures. Overlap between asthma and acute bronchitis stays overlap. |
| Exact synonym map | "Painful urination" becomes `burning urination` before scoring, and unknown wording is listed back to the user. | A phrase that is not in the map is ignored. There is no fuzzy match and no spell correction, so a typo falls through as unrecognized. |
| Refuse below 0.40 or inside a 0.08 gap, and refuse `cough`, `fatigue`, or `headache` alone | A vague input stays a refusal with a reason, which the page can explain and the user can still save. | A real but uncommon combination can be withheld. The thresholds are fixed constants, chosen for this demo, and are not calibrated on patients. |
| Top three labels at or above 0.08 | A clear match can still show a nearby alternative. | The page can look like a differential. The copy on the card says the percentage is the model's probability on synthetic data. |
| Red-flag notes beside the score | Chest pain, shortness of breath, and wheezing always add the same urgent-care sentence, even when a condition is suggested. | The note is a string lookup. It is not a triage score and it does not change the ranking. |
| Validate again in `PredictRequest` | The form checks length and count, and the API rejects the same bad bodies with HTTP 422 if the form is skipped. | Rules are written twice, in `check.js` and `schemas.py`. The server copy is the one that holds. |
| Last result in `sessionStorage`, save only on request | A refresh of `/results` still shows the check, and symptom text hits disk only after **Save results**. Closing the tab drops an unsaved check. | The session value is not shared across browsers. A saved file is the only copy that survives. |
| One JSON file per save, UUID name, mode `0600` | No database to run. The id is generated by the server, and a non-UUID id cannot resolve to a path outside `data/saved/`. | Listing reads every file in the directory, capped at 50. There is no user, no expiry, and no encryption beyond the file mode. |
| Render with `textContent` | A symptom string is shown as text. HTML-like input stays on the page as characters. | The results page cannot format a symptom. That is acceptable because symptoms are short labels. |
| Listen on `127.0.0.1` only | A laptop demo does not need accounts, cookies, or TLS. | Anyone who can reach the process can list and read saved checks. The README says to keep the port off the network. |

A few of those choices are easy to undo later, and a few are the point of the demo:

- Swapping the estimator means retraining and keeping `predict_proba`, because `select_predictions` thresholds probabilities. A model that only returns a class label would need a different refusal rule.
- Adding a symptom means editing its profile in `vocabulary.py` and training again. The running process keeps the bundle it loaded at startup.
- Putting this on a shared host means adding authentication before `data/saved/` is reachable. File mode `0600` only helps against other users on the same machine.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/symptoms` | Vocabulary used as input suggestions |
| `GET` | `/api/model` | Algorithm name and held-out scores |
| `POST` | `/api/predict` | Body: `{"symptoms": ["sore throat"]}` |
| `POST` | `/api/results` | Save a prediction payload |
| `GET` | `/api/results` | List saved checks |
| `GET` | `/api/results/{id}` | Open one saved check |

A prediction that cannot be made returns HTTP 200 with `"status": "no_prediction"` and an empty `predictions` list. Invalid input returns HTTP 422 with a `detail` string. An unexpected model failure returns HTTP 503 with a fixed message and no file paths.

## Tests

`pytest` covers training quality (held-out accuracy and macro F1 at least 0.75), synonym mapping, distinctive cases, refusals, the chest-pain note, API validation, a forced model exception, and save / list / reopen. The suite trains a throwaway model under a temp directory. It does not depend on `artifacts/symptom_model.joblib`.

## Project layout

```
healthtrack/vocabulary.py   condition profiles, synonyms, red-flag notes
healthtrack/training.py     synthetic cases, fit, evaluation
healthtrack/predictor.py    normalize text and decide whether to suggest
healthtrack/storage.py      UUID JSON saves
healthtrack/main.py         pages and API
healthtrack/templates/      symptom form and results page
healthtrack/static/         styles and page scripts
tests/                      pytest suite
```

## Demo outline

Record a screen share with your webcam on, about five to eight minutes.

1. Start the app and show the disclaimer on the symptom form.
2. Submit with no symptoms and show the validation message. Mention the same check exists in `PredictRequest` in `healthtrack/schemas.py`.
3. Use **Example: allergy symptoms**, open the results, and point at the condition name and probability. Save it, then open it from Saved results.
4. Use **Example: one vague symptom** and **Example: vague pair**, then type an unknown symptom such as `zigzag elbow`. For each, read the "No prediction" message.
5. Enter `heartburn` and `chest pain` and show the urgent-care note next to the suggestion.
6. Spend one to two minutes in the code, in this order:
   - `healthtrack/vocabulary.py`: profiles are the entire medical content of the model, and they are invented.
   - `healthtrack/training.py`: how a case is sampled, why the split is stratified, and why logistic regression is enough.
   - `healthtrack/predictor.py`: `predict` and `select_predictions`. This is the refusal rule, and it is why a weak input does not become a confident label.
   - Mention the holdout score is about 0.98 and the three confusion pairs, and say plainly that this does not transfer to real patients.

## AI usage

Cursor’s coding agent (Grok 4.7) drafted this repository: the synthetic profiles, training pipeline, prediction rules, FastAPI service, pages, tests, and this README.

Checked after that draft:

- `pytest` — 21 tests passed.
- `python -m healthtrack.train` — held-out accuracy 0.983 and macro F1 0.983, with the three confusion pairs listed above. Those figures were copied from `artifacts/evaluation.json`, not estimated.
- The running app was clicked through for an empty submit, the allergy example, save and reopen, the vague-symptom refusals, an unknown symptom, and the chest-pain note.
- A symptom containing HTML-like text was checked to confirm the results page shows it as text.

The demo video still has to be recorded by the person submitting the work. The held-out scores describe the synthetic test split only.
