"""Exports real samples (from the LIAR test split) and the trained model for the browser version.
Run after train.py:  python export_web.py"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import data_utils as du

ROOT = Path(__file__).resolve().parent
model = joblib.load(ROOT / "artifacts" / "truthlens_model.joblib")
tf, clf = model.named_steps["tfidf"], model.named_steps["clf"]

terms = tf.get_feature_names_out()
web = {"intercept": round(float(clf.intercept_[0]), 6), "stop": sorted(ENGLISH_STOP_WORDS),
       "terms": {t: [round(float(i), 5), round(float(c), 5)] for t, i, c in zip(terms, tf.idf_, clf.coef_[0])}}
(ROOT / "web" / "model.json").write_text(json.dumps(web, separators=(",", ":")))

# Real held-out test records: 3 correct per class + 1 wrong per class (deterministic seed).
test = du.load_all()[0]["test"].copy()
test["pred"] = model.predict(test["text"])
test["score"] = model.predict_proba(test["text"])[:, 1]
test = test[test["text"].str.split().str.len().between(8, 30)]
rng = np.random.RandomState(7)
picks = []
for tgt in (0, 1):
    for ok, n in ((True, 3), (False, 1)):
        sub = test[(test.target == tgt) & ((test.pred == tgt) == ok)]
        picks.append(sub.iloc[rng.permutation(len(sub))[:n]])
import pandas as pd
s = pd.concat(picks)
samples = [{"text": r.text, "human_label": r.raw_label, "model_says": du.TARGET_NAMES[int(r.pred)],
            "correct": bool(r.pred == r.target)} for r in s.itertuples()]
(ROOT / "artifacts" / "samples.json").write_text(json.dumps(samples, indent=2))
print("model.json bytes:", (ROOT / "web" / "model.json").stat().st_size, "| samples:", len(samples))
for x in samples: print(f"  [{x['human_label']:11s}] model={x['model_says']:15s} {x['text'][:90]}")
