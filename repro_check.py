"""Cross-machine reproducibility check for E1 (RESEARCH-PLAN v3 §9).

Re-runs one model family on one feature set for repetition 1 (outer folds 0-4) from the
saved folds, and compares the new test predictions and macro-F1 with the saved main run.

Usage (from the repository root, with the environment from requirements-lock.txt):
    python repro_check.py [--family M4_LGBM] [--fs T+B]

Writes results/e1/repro_check_<hostname>.json. Library documentation does not guarantee
identical floating-point results across operating systems, CPUs or BLAS builds, so any
difference is reported against the repeated-CV standard deviation of the saved run.
"""
from __future__ import annotations

import os

os.environ.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "VECLIB_MAXIMUM_THREADS": "1"})

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

WS = Path(__file__).resolve().parent                  # repository root
sys.path.insert(0, str(WS / "src"))
from thesis_xai import e1  # noqa: E402
from thesis_xai.config import RESULTS, RIBEIRO_CSV  # noqa: E402


def phash(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="M4_LGBM", choices=e1.FAMILIES)
    ap.add_argument("--fs", default="T+B", choices=e1.FEATURE_SETS)
    args = ap.parse_args()

    e1dir = RESULTS / "e1"
    proc = e1.processed_dir()
    # Data integrity (plan §9): the raw CSV, if present, must match the recorded SHA-256, and the
    # prepared table and folds must match the hashes notebook E1_01 recorded.
    src = RIBEIRO_CSV
    data_ok = None
    if src.exists():
        data_ok = e1.sha256(src) == e1.DATA_SHA256
        if not data_ok:
            sys.exit("raw data SHA-256 mismatch: stop (plan §9)")
    summary = json.loads((e1dir / "eda_summary.json").read_text())
    for name in (e1.MODEL_TABLE, e1.FOLDS_FILE):
        rec = summary.get("prepared_file_sha256", {}).get(name)
        if rec is not None and e1.sha256(proc / name) != rec:
            sys.exit(f"{name} differs from the file notebook E1_01 wrote: stop")
    tab = pd.read_parquet(proc / e1.MODEL_TABLE)
    folds = pd.read_csv(proc / e1.FOLDS_FILE)
    assert (tab.user_id.to_numpy()[folds.row] == folds.user_id).all(), "folds do not match the modelling table"
    T = e1.text_columns(tab.columns)
    fs = e1.feature_sets(T)
    X, y = tab[fs["T+B+"]], tab.y.to_numpy()
    fits = pd.read_csv(e1dir / "main" / "fits.csv")
    ref = fits[(fits.family == args.family) & (fits.fs == args.fs)]

    rows = []
    for o in range(5):
        test = np.sort(folds.loc[folds.outer_id == o, "row"].to_numpy())
        train = np.setdiff1d(np.arange(len(y)), test)
        new = e1.nested_fit(args.family, args.fs, fs[args.fs], X, y, train, test, o)
        saved = joblib.load(e1dir / "main" / "tasks" / f"{args.family}__{args.fs.replace('+', 'p')}__{o:02d}.joblib")
        f1_new = e1.metrics(y[test], new["p_test"], new["threshold"])["macro_f1"]
        f1_saved = float(ref.loc[ref.outer_id == o, "macro_f1"].iloc[0])
        rows.append({"outer_id": o, "identical_predictions": phash(new["p_test"]) == phash(saved["p_test"]),
                     "max_abs_prob_diff": float(np.abs(new["p_test"] - saved["p_test"]).max()),
                     "same_params": new["params"] == saved["params"],
                     "same_threshold": new["threshold"] == saved["threshold"],
                     "macro_f1_saved": f1_saved, "macro_f1_new": f1_new, "macro_f1_diff": f1_new - f1_saved})
    out = pd.DataFrame(rows)
    # Does this family's rank among the five families (mean macro-F1 for this feature set) change
    # when its repetition-1 values are replaced by the re-run values? (plan §9)
    same_fs = fits[fits.fs == args.fs].copy()
    before = same_fs.groupby("family").macro_f1.mean().rank(ascending=False)
    new_vals = dict(zip(out.outer_id, out.macro_f1_new))
    mask = (same_fs.family == args.family) & same_fs.outer_id.isin(new_vals)
    same_fs.loc[mask, "macro_f1"] = same_fs.loc[mask, "outer_id"].map(new_vals)
    after = same_fs.groupby("family").macro_f1.mean().rank(ascending=False)
    report = {"family": args.family, "fs": args.fs, "data_sha256_ok": data_ok,
              "family_rank_before": float(before[args.family]), "family_rank_after": float(after[args.family]),
              "ranking_changed": bool((before != after).any()),
              "host": platform.node(), "run_info": e1.run_info(),
              "all_identical": bool(out.identical_predictions.all()),
              "max_abs_macro_f1_diff": float(out.macro_f1_diff.abs().max()),
              "repeated_cv_sd_macro_f1": float(ref.macro_f1.std()),
              "folds": rows}
    path = e1dir / f"repro_check_{platform.node().split('.')[0]}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(out.to_string(index=False))
    print(f"\nidentical: {report['all_identical']}  max |Δ macro-F1| = {report['max_abs_macro_f1_diff']:.5f}"
          f"  (repeated-CV SD = {report['repeated_cv_sd_macro_f1']:.4f})\nreport: {path}")


if __name__ == "__main__":
    main()
