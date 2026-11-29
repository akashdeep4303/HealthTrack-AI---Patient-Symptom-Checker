"""Symptom profiles for the synthetic training set.

These are invented patterns for a classroom model. They are not a clinical
ontology, and they are not derived from patient records.
"""

DISCLAIMER = (
    "HealthTrack AI is a fictional teaching demo. Suggestions come from a model "
    "trained only on synthetic cases, not real patients. They are not a diagnosis "
    "and are not medical advice. Talk to a qualified clinician about your symptoms."
)

# A symptom that shows up in this many profiles is too common to score alone.
NONSPECIFIC_MIN_CONDITIONS = 4

PROFILES: dict[str, list[str]] = {
    "Common cold": [
        "runny nose",
        "sneezing",
        "sore throat",
        "cough",
        "congestion",
    ],
    "Influenza": [
        "fever",
        "body aches",
        "fatigue",
        "cough",
        "headache",
        "chills",
    ],
    "Migraine": [
        "headache",
        "nausea",
        "light sensitivity",
        "sound sensitivity",
        "visual disturbances",
    ],
    "Gastroenteritis": [
        "nausea",
        "vomiting",
        "diarrhea",
        "abdominal pain",
        "fever",
    ],
    "Allergic rhinitis": [
        "sneezing",
        "runny nose",
        "itchy eyes",
        "congestion",
        "watery eyes",
    ],
    "Asthma": [
        "shortness of breath",
        "wheezing",
        "chest tightness",
        "cough",
    ],
    "Urinary tract infection": [
        "frequent urination",
        "burning urination",
        "pelvic pain",
    ],
    "Acid reflux": [
        "heartburn",
        "regurgitation",
        "chest pain",
        "sour taste",
    ],
    "Sinusitis": [
        "facial pain",
        "congestion",
        "headache",
        "postnasal drip",
        "runny nose",
    ],
    "Acute bronchitis": [
        "cough",
        "productive cough",
        "chest tightness",
        "fatigue",
        "shortness of breath",
    ],
    "Iron-deficiency anemia": [
        "fatigue",
        "pale skin",
        "shortness of breath",
        "dizziness",
        "headache",
    ],
    "Dehydration": [
        "dizziness",
        "fatigue",
        "increased thirst",
        "dry mouth",
        "headache",
    ],
}

CONDITION_NOTES: dict[str, str] = {
    "Common cold": "In the synthetic data, this cluster is a mild upper-airway pattern. Only a clinician can tell a cold from something else.",
    "Influenza": "In the synthetic data, fever with body aches and fatigue often lands here. This is not a flu test.",
    "Migraine": "In the synthetic data, headache with light or sound sensitivity often lands here. Sudden or unusual head pain needs a clinician.",
    "Gastroenteritis": "In the synthetic data, nausea with vomiting or diarrhea often lands here. This does not identify a cause.",
    "Allergic rhinitis": "In the synthetic data, sneezing with itchy or watery eyes often lands here rather than with a cold.",
    "Asthma": "In the synthetic data, wheezing with chest tightness often lands here. New or severe breathing trouble needs urgent care.",
    "Urinary tract infection": "In the synthetic data, burning urination with frequency often lands here. A lab test is what actually confirms an infection.",
    "Acid reflux": "In the synthetic data, heartburn with a sour taste often lands here. Chest pain can have serious causes.",
    "Sinusitis": "In the synthetic data, facial pain with congestion often lands here. This does not show whether a sinus problem is viral or bacterial.",
    "Acute bronchitis": "In the synthetic data, a cough with mucus and fatigue often lands here. It overlaps with colds and asthma in this dataset.",
    "Iron-deficiency anemia": "In the synthetic data, fatigue with pale skin and dizziness often lands here. Only a blood test can show anemia.",
    "Dehydration": "In the synthetic data, thirst with dizziness and a dry mouth often lands here. This is not a measure of how dehydrated someone is.",
}

RED_FLAGS: dict[str, str] = {
    "chest pain": (
        "Chest pain can be serious. If it is severe, sudden, or comes with "
        "trouble breathing, seek urgent care instead of relying on this demo."
    ),
    "shortness of breath": (
        "Sudden or severe trouble breathing needs urgent medical attention."
    ),
    "wheezing": (
        "New or worsening wheezing should be checked by a clinician, urgently "
        "if breathing is difficult."
    ),
}

# Everyday wording mapped onto the feature names above.
SYNONYM_EXTRAS: dict[str, str] = {
    "rhinorrhea": "runny nose",
    "stuffy nose": "congestion",
    "blocked nose": "congestion",
    "nasal congestion": "congestion",
    "high temperature": "fever",
    "temperature": "fever",
    "feverish": "fever",
    "throat pain": "sore throat",
    "scratchy throat": "sore throat",
    "body ache": "body aches",
    "muscle aches": "body aches",
    "myalgia": "body aches",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhausted": "fatigue",
    "exhaustion": "fatigue",
    "head pain": "headache",
    "throbbing head": "headache",
    "throwing up": "vomiting",
    "vomit": "vomiting",
    "stomach pain": "abdominal pain",
    "stomach ache": "abdominal pain",
    "tummy pain": "abdominal pain",
    "belly pain": "abdominal pain",
    "short of breath": "shortness of breath",
    "breathlessness": "shortness of breath",
    "difficulty breathing": "shortness of breath",
    "trouble breathing": "shortness of breath",
    "wheeze": "wheezing",
    "tight chest": "chest tightness",
    "peeing a lot": "frequent urination",
    "urinating often": "frequent urination",
    "painful urination": "burning urination",
    "burning when urinating": "burning urination",
    "dysuria": "burning urination",
    "heart burn": "heartburn",
    "acid reflux": "heartburn",
    "sensitive to light": "light sensitivity",
    "photophobia": "light sensitivity",
    "sensitive to sound": "sound sensitivity",
    "vision changes": "visual disturbances",
    "aura": "visual disturbances",
    "sinus pain": "facial pain",
    "post nasal drip": "postnasal drip",
    "pale": "pale skin",
    "looking pale": "pale skin",
    "dizzy": "dizziness",
    "lightheaded": "dizziness",
    "light headed": "dizziness",
    "very thirsty": "increased thirst",
    "excessive thirst": "increased thirst",
    "thirst": "increased thirst",
    "loose stools": "diarrhea",
    "diarrhoea": "diarrhea",
    "phlegm": "productive cough",
    "mucus": "productive cough",
    "coughing up mucus": "productive cough",
    "cough with phlegm": "productive cough",
}


def feature_names(profiles: dict[str, list[str]] | None = None) -> list[str]:
    chosen = profiles or PROFILES
    return sorted({symptom for symptoms in chosen.values() for symptom in symptoms})


def build_synonyms(profiles: dict[str, list[str]] | None = None) -> dict[str, str]:
    known = set(feature_names(profiles))
    mapping = {symptom: symptom for symptom in known}
    mapping.update(SYNONYM_EXTRAS)
    unknown = sorted({target for target in mapping.values() if target not in known})
    if unknown:
        raise ValueError(f"Synonyms point at unknown symptoms: {', '.join(unknown)}")
    return mapping


def nonspecific_symptoms(profiles: dict[str, list[str]] | None = None) -> set[str]:
    chosen = profiles or PROFILES
    counts: dict[str, int] = {}
    for symptoms in chosen.values():
        for symptom in set(symptoms):
            counts[symptom] = counts.get(symptom, 0) + 1
    return {
        symptom
        for symptom, count in counts.items()
        if count >= NONSPECIFIC_MIN_CONDITIONS
    }
