"""
TruthLens AI - dataset utilities (Phase 2).

Loads the official LIAR splits, cleans them, and applies the documented
experimental label mapping. Reused later by train.py.

LIAR columns (no header row in the .tsv files):
 1 id | 2 label | 3 statement | 4 subject | 5 speaker | 6 job_title | 7 state
 8 party | 9-13 speaker's historical counts (barely_true, false, half_true,
 mostly_true, pants_on_fire) | 14 context

Only `statement` (text) and `label` are used for modelling.
"""
import csv
import re
from pathlib import Path

import pandas as pd

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
SPLIT_FILES = {"train": "train.tsv", "valid": "valid.tsv", "test": "test.tsv"}

COLUMNS = [
    "id", "label", "statement", "subject", "speaker", "job_title", "state",
    "party", "barely_true_count", "false_count", "half_true_count",
    "mostly_true_count", "pants_fire_count", "context",
]

# Experimental labeling decision (NOT an objective definition of credibility).
RELIABLE_LABELS = ["true", "mostly-true"]
MISLEADING_LABELS = ["barely-true", "false", "pants-fire"]
EXCLUDED_LABELS = ["half-true"]
VALID_RAW_LABELS = RELIABLE_LABELS + MISLEADING_LABELS + EXCLUDED_LABELS

# Binary target: misleading-like is the positive class (1) because the tool is a
# screening aid for potentially misleading claims.
TARGET_NAMES = {0: "reliable-like", 1: "misleading-like"}
LABEL_MAP = {**{l: 0 for l in RELIABLE_LABELS}, **{l: 1 for l in MISLEADING_LABELS}}


class DatasetError(Exception):
    """Raised for missing or malformed dataset files (shown to the user clearly)."""


def clean_text(text: str) -> str:
    """Light cleaning: normalise unicode spaces, collapse whitespace, strip.
    Lowercasing/stop-word removal is done by TfidfVectorizer inside the model
    Pipeline so training and prediction stay consistent."""
    text = str(text).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", text).strip()


def load_raw_split(split: str) -> pd.DataFrame:
    """Read one official split exactly as provided (no cleaning)."""
    if split not in SPLIT_FILES:
        raise DatasetError(f"Unknown split '{split}'. Use one of {list(SPLIT_FILES)}.")
    path = DATASET_DIR / SPLIT_FILES[split]
    if not path.exists():
        raise DatasetError(
            f"Dataset file not found: {path}\n"
            "Place the official LIAR train.tsv, valid.tsv and test.tsv in the "
            "'dataset' folder (see dataset/README.txt). No data is generated automatically."
        )
    try:
        df = pd.read_csv(
            path, sep="\t", header=None, names=COLUMNS, dtype=str,
            keep_default_na=False, quoting=csv.QUOTE_NONE, encoding="utf-8",
        )
    except Exception as exc:  # malformed file
        raise DatasetError(f"Could not read {path.name}: {exc}") from exc
    if df.shape[1] != len(COLUMNS):
        raise DatasetError(f"{path.name} has {df.shape[1]} columns, expected {len(COLUMNS)}.")
    return df


def clean_split(df: pd.DataFrame):
    """Clean one raw split. Returns (cleaned_df, stats). Nothing is invented:
    rows are only dropped (never edited beyond whitespace normalisation)."""
    stats = {"raw_rows": len(df)}
    df = df.copy()
    df["label"] = df["label"].str.strip().str.lower()
    df["statement"] = df["statement"].map(clean_text)

    missing = (df["statement"] == "") | (df["label"] == "")
    stats["dropped_missing_or_empty"] = int(missing.sum())
    df = df[~missing]

    unknown = ~df["label"].isin(VALID_RAW_LABELS)
    stats["dropped_unknown_label"] = int(unknown.sum())
    df = df[~unknown]

    stats["rows_after_cleaning"] = len(df)
    return df.reset_index(drop=True), stats


def apply_label_mapping(df: pd.DataFrame):
    """Apply the documented binary grouping and exclude 'half-true'.
    Returns (binary_df with 'text','target','target_name','raw_label', stats)."""
    stats = {"rows_before_mapping": len(df),
             "excluded_half_true": int(df["label"].isin(EXCLUDED_LABELS).sum())}
    out = df[~df["label"].isin(EXCLUDED_LABELS)].copy()
    out["target"] = out["label"].map(LABEL_MAP).astype(int)
    out["target_name"] = out["target"].map(TARGET_NAMES)
    out = out.rename(columns={"statement": "text", "label": "raw_label"})
    out = out[["id", "text", "raw_label", "target", "target_name"]].reset_index(drop=True)
    stats["rows_after_mapping"] = len(out)
    return out, stats


def load_all(verbose: bool = False):
    """Load -> clean -> map all three official splits.
    Returns ({'train','valid','test'} binary DataFrames, report dict)."""
    data, report = {}, {}
    for split in SPLIT_FILES:
        raw = load_raw_split(split)
        cleaned, s1 = clean_split(raw)
        mapped, s2 = apply_label_mapping(cleaned)
        data[split] = mapped
        report[split] = {**s1, **s2, "raw_label_counts": cleaned["label"].value_counts().to_dict()}
        if verbose:
            print(split, report[split])
    return data, report
