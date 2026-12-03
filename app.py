import __main__
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier

BASE = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE / "templates"))


# ---- Same helpers/classes as your Colab notebook (needed to open the saved model) ----
class OrdinalThresholdExpert(BaseEstimator, ClassifierMixin):
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, X, y):
        self.models_ = []
        self.classes_ = np.array([0, 1, 2])
        for threshold in (1, 2):
            yy = (np.asarray(y) >= threshold).astype(int)
            counts = np.bincount(yy, minlength=2)
            weights = np.where(yy == 1, len(yy) / (2 * max(counts[1], 1)), len(yy) / (2 * max(counts[0], 1)))
            m = HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=13, learning_rate=.05,
                                               l2_regularization=2.0, random_state=self.random_state)
            m.fit(X, yy, sample_weight=weights)
            self.models_.append(m)
        return self

    def predict_proba(self, X):
        q1 = self.models_[0].predict_proba(X)[:, 1]
        q2 = self.models_[1].predict_proba(X)[:, 1]
        q2 = np.minimum(q1, q2)
        p = np.column_stack([1 - q1, q1 - q2, q2])
        p = np.clip(p, 1e-9, 1)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


# The model was pickled inside a notebook, where this class lived in __main__.
__main__.OrdinalThresholdExpert = OrdinalThresholdExpert


def safe_probs(p):
    p = np.maximum(np.asarray(p, float), 1e-10)
    return p / p.sum(axis=1, keepdims=True)


def temp_apply(p, T):
    logits = np.log(safe_probs(p)) / T
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


bundle = joblib.load(BASE / "lorca_bundle.joblib")
LABELS = ["Low", "Medium", "High"]

# form field -> dataset column name
FIELD_TO_COLUMN = {
    "tuition": "Tuition",
    "exam_frequency": "Exam_Frequency",
    "sleep_hours": "Sleep_Hours",
    "assignment_load": "Assignment_Load",
    "screen_time": "Screen_Time",
    "family_income": "Family_Income_Level",
    "peer_pressure": "Peer_Pressure",
    "anxiety_level": "Anxiety_Level",
    "family_support": "Family_Support",
    "social_media_use": "Social_Media_Use",
    "physical_exercise": "Physical_Exercise",
}
CHOICE_FIELDS = {"tuition", "family_income", "physical_exercise"}
SYNONYMS = {"yes": ["yes", "y", "true", "1"], "no": ["no", "n", "false", "0"]}


def encode_choice(column, answer):
    """Turn 'yes'/'no'/'low'/'medium'/'high' into the exact value used in training."""
    levels = bundle["levels"][column]
    by_text = {str(v).strip().lower(): v for v in levels}
    for key in SYNONYMS.get(answer, [answer]):
        if key in by_text:
            return by_text[key]
    ordered = sorted(levels)  # numeric coding: lowest = no/low, highest = yes/high
    if answer in ("no", "low"):
        return ordered[0]
    if answer == "medium":
        return ordered[len(ordered) // 2]
    return ordered[-1]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    d = request.get_json()
    try:
        row = {}
        for field, column in FIELD_TO_COLUMN.items():
            row[column] = encode_choice(column, d[field]) if field in CHOICE_FIELDS else float(d[field])
    except (KeyError, ValueError):
        return jsonify({"error": "Please answer every question."}), 400

    X = pd.DataFrame([row])[bundle["features"]]
    z = bundle["pre"].transform(X)
    h = np.column_stack([safe_probs(m.predict_proba(z)) for m in bundle["experts"]])
    p = temp_apply(safe_probs(bundle["meta"].predict_proba(h)), bundle["T"])[0]
    return jsonify({"stress_level": LABELS[int(p.argmax())],
                    "probabilities": {k: round(float(v), 3) for k, v in zip(LABELS, p)}})


if __name__ == "__main__":
    app.run(debug=True)