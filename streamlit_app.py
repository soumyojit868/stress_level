import __main__
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier


# ---- Same class/helpers as your Colab notebook (needed to open the saved model) ----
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


@st.cache_resource
def load_bundle():
    return joblib.load("lorca_bundle.joblib")


bundle = load_bundle()
LABELS = ["Low", "Medium", "High"]
SYNONYMS = {"yes": ["yes", "y", "true", "1"], "no": ["no", "n", "false", "0"]}


def encode_choice(column, answer):
    """Turn 'yes'/'no'/'low'/'medium'/'high' into the exact value used in training."""
    levels = bundle["levels"][column]
    by_text = {str(v).strip().lower(): v for v in levels}
    for key in SYNONYMS.get(answer, [answer]):
        if key in by_text:
            return by_text[key]
    ordered = sorted(levels)
    if answer in ("no", "low"):
        return ordered[0]
    if answer == "medium":
        return ordered[len(ordered) // 2]
    return ordered[-1]


# ------------------------------- Page -------------------------------
st.set_page_config(page_title="Student stress check", page_icon="🧠")
st.title("Student stress check")
st.write("Answer 11 quick questions. The model estimates your stress level.")

with st.form("stress_form"):
    tuition = st.radio("Do you take tuition?", ["Yes", "No"], horizontal=True, index=None)
    exam = st.slider("How often do you have exams? (1 = rarely, 10 = constantly)", 1, 10, 5)
    sleep = st.number_input("How many hours do you sleep per night?", 0.0, 16.0, 7.0, step=0.5)
    assignment = st.slider("Assignment load (1 = light, 10 = heavy)", 1, 10, 5)
    screen = st.slider("Screen time (1 = very little, 10 = all day)", 1, 10, 5)
    income = st.selectbox("Family income level", ["Low", "Medium", "High"], index=None, placeholder="Choose one")
    peer = st.slider("Peer pressure (1 = none, 10 = intense)", 1, 10, 5)
    anxiety = st.slider("Anxiety level (1 = calm, 10 = very anxious)", 1, 10, 5)
    support = st.slider("Family support (1 = none, 10 = excellent)", 1, 10, 5)
    social = st.slider("Social media use (1 = rarely, 10 = constantly)", 1, 10, 5)
    exercise = st.radio("Do you do physical exercise?", ["Yes", "No"], horizontal=True, index=None)
    go = st.form_submit_button("Predict my stress level")

if go:
    if tuition is None or income is None or exercise is None:
        st.error("Please answer every question.")
    else:
        row = {
            "Tuition": encode_choice("Tuition", tuition.lower()),
            "Exam_Frequency": float(exam),
            "Sleep_Hours": float(sleep),
            "Assignment_Load": float(assignment),
            "Screen_Time": float(screen),
            "Family_Income_Level": encode_choice("Family_Income_Level", income.lower()),
            "Peer_Pressure": float(peer),
            "Anxiety_Level": float(anxiety),
            "Family_Support": float(support),
            "Social_Media_Use": float(social),
            "Physical_Exercise": encode_choice("Physical_Exercise", exercise.lower()),
        }
        X = pd.DataFrame([row])[bundle["features"]]
        z = bundle["pre"].transform(X)
        h = np.column_stack([safe_probs(m.predict_proba(z)) for m in bundle["experts"]])
        p = temp_apply(safe_probs(bundle["meta"].predict_proba(h)), bundle["T"])[0]
        level = LABELS[int(p.argmax())]

        st.subheader(f"Predicted stress level: {level}")
        st.bar_chart(pd.DataFrame({"Probability": p}, index=LABELS))
        st.caption("This is a model estimate, not a medical diagnosis. If you feel overwhelmed, "
                   "talk to someone you trust or a counsellor.")