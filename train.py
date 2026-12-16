"""
TruthLens AI - model training and evaluation.
Run:  python train.py
Trains TF-IDF + Logistic Regression on the official LIAR train split, evaluates on
the official validation and test splits, and saves the model and measured metrics.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

import data_utils as du

ART = Path(__file__).resolve().parent / "artifacts"


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=50000)),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)),
    ])


def evaluate(model, df):
    y, pred = df["target"].values, model.predict(df["text"])
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], average=None, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "precision_misleading": float(p[0]), "recall_misleading": float(r[0]), "f1_misleading": float(f[0]),
        "precision_macro": float(pm), "recall_macro": float(rm), "f1_macro": float(fm),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "class_counts": {"reliable-like": int((y == 0).sum()), "misleading-like": int((y == 1).sum())},
        "majority_class_accuracy": float(max((y == 0).mean(), (y == 1).mean())),
    }


def main():
    data, _ = du.load_all()
    train, valid, test = data["train"], data["valid"], data["test"]

    # Leakage control: drop duplicate statements inside train and any train statement that
    # also appears in valid/test. Valid and test are never modified.
    n0 = len(train)
    key = train["text"].str.lower()
    held_out = set(valid["text"].str.lower()) | set(test["text"].str.lower())
    train = train[~key.isin(held_out)]
    train = train[~train["text"].str.lower().duplicated()].reset_index(drop=True)
    print(f"train rows {n0} -> {len(train)} after removing duplicates/overlap with valid+test")

    model = build_pipeline().fit(train["text"], train["target"])
    m_valid, m_test = evaluate(model, valid), evaluate(model, test)

    names = np.array(model.named_steps["tfidf"].get_feature_names_out())
    coef = model.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "LIAR (official train/valid/test splits)",
        "label_mapping": {"reliable-like": du.RELIABLE_LABELS, "misleading-like": du.MISLEADING_LABELS,
                          "excluded": du.EXCLUDED_LABELS, "positive_class": "misleading-like"},
        "train_rows_used": int(len(train)), "train_rows_removed_for_leakage_control": int(n0 - len(train)),
        "train_class_counts": {"reliable-like": int((train.target == 0).sum()), "misleading-like": int((train.target == 1).sum())},
        "model": {"vectorizer": "TfidfVectorizer(lowercase, english stop words, ngram 1-2, max_features 50000)",
                  "classifier": "LogisticRegression(max_iter=1500, class_weight=balanced, random_state=42)",
                  "n_features": int(len(names))},
        "validation": m_valid, "test": m_test,
        "top_terms_reliable_like": names[order[:15]].tolist(),
        "top_terms_misleading_like": names[order[::-1][:15]].tolist(),
    }
    ART.mkdir(exist_ok=True)
    joblib.dump(model, ART / "truthlens_model.joblib")
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))

    for name, m in (("VALIDATION", m_valid), ("TEST (held-out)", m_test)):
        print(f"\n{name}  n={m['n']}  majority-class baseline accuracy={m['majority_class_accuracy']:.3f}")
        print(f"  accuracy={m['accuracy']:.3f}  precision(misleading)={m['precision_misleading']:.3f}  "
              f"recall(misleading)={m['recall_misleading']:.3f}  F1(misleading)={m['f1_misleading']:.3f}  macro-F1={m['f1_macro']:.3f}")
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        print(f"  confusion [rows=actual, cols=predicted] reliable-like:[{tn},{fp}]  misleading-like:[{fn},{tp}]")
    print("\nSaved:", ART / "truthlens_model.joblib", "and", ART / "metrics.json")


if __name__ == "__main__":
    try:
        main()
    except du.DatasetError as e:
        raise SystemExit(f"DATASET ERROR: {e}")
