"""TruthLens AI - Streamlit web app.  Run: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH, METRICS_PATH, SAMPLES_PATH = (ROOT / "artifacts" / n for n in ("truthlens_model.joblib", "metrics.json", "samples.json"))
MIN_WORDS = 4

st.set_page_config(page_title="TruthLens AI", page_icon="🔍", layout="wide")
st.markdown("""<style>
.stApp{background:#F5F7FB;color:#172033}
.hero{background:linear-gradient(135deg,#14213D,#2563EB);color:#fff;padding:1.6rem 2rem;border-radius:16px;margin-bottom:1rem}
.hero h1{margin:0;color:#fff;font-size:2rem}.hero p{margin:.2rem 0 0;opacity:.9}
.card{background:#fff;border-radius:14px;padding:1.2rem 1.4rem;box-shadow:0 2px 10px rgba(20,33,61,.08);margin:.6rem 0;color:#172033}
.ok{border-left:6px solid #16A34A}.warn{border-left:6px solid #D97706}
.stButton>button{background:#2563EB;color:#fff;border-radius:10px;border:0;padding:.5rem 1.4rem;font-weight:600}
.stButton>button:hover{background:#14213D;color:#fff}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🔍 TruthLens AI</h1><p>AI-Based News Credibility Analyzer</p></div>', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run 'python train.py' first to train the model.")
    return joblib.load(MODEL_PATH)


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()
metrics, samples = load_json(METRICS_PATH), load_json(SAMPLES_PATH) or []
st.session_state.setdefault("history", [])
st.session_state.setdefault("text", "")


def analyze(text):
    """Return (category, model score for the predicted class) or an error string."""
    text = " ".join(str(text).split())
    if not text:
        return None, "Please enter a headline, claim or article text first."
    if len(text.split()) < MIN_WORDS:
        return None, f"The text is too short. Please enter at least {MIN_WORDS} words."
    if not any(c.isalpha() for c in text):
        return None, "The input must contain readable text, not only numbers or symbols."
    p_mis = float(model.predict_proba([text])[0][1])
    return ("Potentially misleading-like language pattern", p_mis) if p_mis >= 0.5 else ("Likely reliable-like language pattern", 1 - p_mis)


tab_a, tab_m, tab_i = st.tabs(["Analyze", "Model performance", "About"])

with tab_a:
    st.markdown("**Try a real claim from the LIAR test set** (its human fact-check label is shown after you analyze):")
    if samples:
        by_label = {s["text"][:110]: s["text"] for s in samples}

        def pick_sample():
            chosen = st.session_state["sample_choice"]
            if chosen in by_label:
                st.session_state["text"] = by_label[chosen]

        st.selectbox("Sample claims", ["(choose a sample)"] + list(by_label), key="sample_choice",
                     on_change=pick_sample, label_visibility="collapsed")
    text = st.text_area("Paste a news headline, claim or article text", key="text", height=140,
                        placeholder="e.g. Says the unemployment rate has doubled since last year.")
    if st.button("Analyze News"):
        label, result = analyze(text)
        if label is None:
            st.warning(result)
        else:
            css = "warn" if label.startswith("Potentially") else "ok"
            st.markdown(f'<div class="card {css}"><h3 style="margin:0">{label}</h3>'
                        f'<p style="margin:.4rem 0 0">Model score for this category: <b>{result:.0%}</b> (a model estimate, '
                        f'<u>not</u> the probability that the claim is true or false).</p></div>', unsafe_allow_html=True)
            st.progress(result)
            if result < 0.6:
                st.info("The score is close to 50%, so the model is not confident. Treat this as: needs independent verification.")
            st.session_state["history"].insert(0, {"Text": text[:90], "Prediction": label, "Score": f"{result:.0%}"})
    st.markdown('<div class="card warn"><b>Responsible-use notice.</b> TruthLens AI looks only at word patterns learned from '
                'short fact-checked claims. It does not check facts, sources or dates and can be wrong. '
                '<b>Needs independent verification</b> with reputable sources, e.g. PolitiFact, Alt News or Boom.</div>', unsafe_allow_html=True)
    if st.session_state["history"]:
        st.subheader("Analysis history (this session)")
        st.dataframe(pd.DataFrame(st.session_state["history"]), width="stretch", hide_index=True)

with tab_m:
    if not metrics:
        st.warning("metrics.json not found. Run 'python train.py'.")
    else:
        t = metrics["test"]
        st.caption(f"Measured on the held-out official LIAR test split ({t['n']} claims). Trained {metrics['trained_at_utc']} UTC.")
        c = st.columns(5)
        c[0].metric("Accuracy", f"{t['accuracy']:.1%}")
        c[1].metric("Precision*", f"{t['precision_misleading']:.1%}")
        c[2].metric("Recall*", f"{t['recall_misleading']:.1%}")
        c[3].metric("F1-score*", f"{t['f1_misleading']:.1%}")
        c[4].metric("Majority baseline", f"{t['majority_class_accuracy']:.1%}")
        st.caption("*For the misleading-like class. The baseline is the accuracy of always guessing the larger class.")
        (tn, fp), (fn, tp) = t["confusion_matrix"]
        st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
        st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual reliable-like", "Actual misleading-like"],
                                  columns=["Predicted reliable-like", "Predicted misleading-like"]))
        st.markdown(f"False positives (reliable-like flagged as misleading-like): **{fp}**. False negatives (missed misleading-like): **{fn}**.")
        v = metrics["validation"]
        st.caption(f"Validation split: accuracy {v['accuracy']:.1%}, F1 {v['f1_misleading']:.1%} ({v['n']} claims).")

with tab_i:
    st.markdown("""
**What it is.** A first-pass screening tool: TF-IDF features and a Logistic Regression classifier trained on the LIAR dataset.

**Labels.** Experimental grouping (not an objective definition of credibility): true and mostly-true = reliable-like;
barely-true, false and pants-fire = misleading-like; half-true excluded.

**Limitations.** LIAR holds short political claims, not full articles. The model learns wording patterns, not facts, so it can be wrong
in both directions. Accuracy is modest (see the performance tab). It has no live fact-checking or source retrieval.

*Project: PSIT Kanpur, CSE (Artificial Intelligence).*
""")
