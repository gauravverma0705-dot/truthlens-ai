"""
TruthLens AI - dataset verification (Phase 2).
Run:  python verify_dataset.py
Prints measured facts about the real dataset files. Nothing is simulated.
"""
import hashlib

import pandas as pd

import data_utils as du

# Split sizes reported for the official LIAR release (Wang, 2017).
EXPECTED_ROWS = {"train": 10269, "valid": 1284, "test": 1283}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    print("=" * 70, "\nTRUTHLENS AI - DATASET VERIFICATION\n", "=" * 70, sep="")
    raw, cleaned = {}, {}
    ok = True

    print("\n[1] FILES AND RAW SIZE")
    for split, fname in du.SPLIT_FILES.items():
        path = du.DATASET_DIR / fname
        raw[split] = du.load_raw_split(split)
        match = len(raw[split]) == EXPECTED_ROWS[split]
        ok &= match
        print(f"  {fname:10s} rows={len(raw[split]):6d} expected={EXPECTED_ROWS[split]:6d} "
              f"{'OK' if match else 'MISMATCH'}  sha256={sha256(path)[:16]}...")

    print("\n[2] CLEANING (rows dropped, nothing invented)")
    for split in du.SPLIT_FILES:
        cleaned[split], st = du.clean_split(raw[split])
        print(f"  {split:6s} {st}")

    print("\n[3] RAW 6-CLASS LABEL DISTRIBUTION (after cleaning)")
    table = pd.DataFrame({s: cleaned[s]["label"].value_counts() for s in cleaned}).reindex(du.VALID_RAW_LABELS)
    table["total"] = table.sum(axis=1)
    print(table.to_string())

    print("\n[4] BINARY MAPPING  (reliable-like=0, misleading-like=1, half-true excluded)")
    mapped = {}
    for split in du.SPLIT_FILES:
        mapped[split], st = du.apply_label_mapping(cleaned[split])
        print(f"  {split:6s} excluded half-true={st['excluded_half_true']}  kept={st['rows_after_mapping']}")
    rows = []
    for split, df in mapped.items():
        c = df["target_name"].value_counts()
        n = len(df)
        rows.append({"split": split, "reliable-like": c.get("reliable-like", 0),
                     "misleading-like": c.get("misleading-like", 0), "total": n,
                     "% misleading-like": round(100 * c.get("misleading-like", 0) / n, 1)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n[5] INTEGRITY CHECKS")
    for split, df in mapped.items():
        print(f"  {split:6s} unique ids={df['id'].nunique()}/{len(df)}  "
              f"duplicate texts within split={int(df['text'].duplicated().sum())}")
    sets = {s: set(df["text"].str.lower()) for s, df in mapped.items()}
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        print(f"  identical statements shared by {a} & {b}: {len(sets[a] & sets[b])}")
    ids = {s: set(df["id"]) for s, df in mapped.items()}
    id_overlap = sum(len(ids[a] & ids[b]) for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")])
    print(f"  shared record ids across splits: {id_overlap}")
    ok &= id_overlap == 0

    print("\n[6] STATEMENT LENGTH (words) - confirms LIAR = short claims, not articles")
    for split, df in mapped.items():
        w = df["text"].str.split().str.len()
        print(f"  {split:6s} min={w.min()} median={int(w.median())} mean={w.mean():.1f} max={w.max()}")

    print("\n[7] REAL SAMPLE RECORDS (first 3 per class, train split)")
    for name in du.TARGET_NAMES.values():
        print(f"  -- {name} --")
        for _, r in mapped["train"][mapped["train"]["target_name"] == name].head(3).iterrows():
            print(f"     [{r['raw_label']}] {r['text'][:140]}")

    print("\n" + "=" * 70)
    print("RESULT:", "ALL CHECKS PASSED" if ok else "CHECKS FAILED - review output above")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except du.DatasetError as e:
        print(f"DATASET ERROR: {e}")
        raise SystemExit(2)
