"""
Revision experiments for the MediRisk-AI paper.

Runs, on the UCI Cleveland data (303 rows, target = num > 0):
  1. Repeated nested CV with EQUAL tuning budget (12 configs each) for
     Logistic Regression, Random Forest and XGBoost.
  2. Ablation: every model with and without the `ca` and `thal` features.
  3. Baseline Brier score (always predict training prevalence) plus Brier for
     every model.
  4. 95% confidence intervals (patient-level bootstrap, 2000 resamples, applied
     to the repeat-averaged metric) and paired bootstrap CIs for differences.

Usage:
    python revision_experiments.py --data cleveland.csv --repeats 5 --out results
The data file is the UCI `processed.cleveland.data` (14 columns, no header,
'?' = missing).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUM = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]


def load(path):
    d = pd.read_csv(path, header=None, names=COLS, na_values="?")
    y = (d["num"] > 0).astype(int).to_numpy()
    return d.drop(columns="num"), y


def preprocessor(drop):
    num = [c for c in NUM if c not in drop]
    cat = [c for c in CAT if c not in drop]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), cat),
    ])


def model_and_grid(name):
    # 12 configurations for every model => equal tuning budget
    if name == "LR":
        return (LogisticRegression(max_iter=5000),
                {"clf__C": list(np.logspace(-3, 2, 12))})
    if name == "RF":
        return (RandomForestClassifier(random_state=0, n_jobs=1),
                {"clf__n_estimators": [200, 400],
                 "clf__max_depth": [3, 5, None],
                 "clf__min_samples_leaf": [1, 3]})
    if name == "XGB":
        return (XGBClassifier(eval_metric="logloss", random_state=0, n_jobs=1,
                              verbosity=0),
                {"clf__n_estimators": [100, 300],
                 "clf__max_depth": [2, 3, 4],
                 "clf__learning_rate": [0.03, 0.1]})
    raise ValueError(name)


def run_oof(X, y, name, drop, repeats, seed):
    """Return array (repeats, n) of out-of-fold probabilities + baseline."""
    oof = np.zeros((repeats, len(y)))
    base = np.zeros((repeats, len(y)))
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    for i, (tr, te) in enumerate(outer.split(X, y)):
        r = i // 5
        est, grid = model_and_grid(name)
        pipe = Pipeline([("pre", preprocessor(drop)), ("clf", est)])
        gs = GridSearchCV(pipe, grid, scoring="roc_auc",
                          cv=StratifiedKFold(3, shuffle=True, random_state=seed + i),
                          n_jobs=-1)
        gs.fit(X.iloc[tr], y[tr])
        oof[r, te] = gs.predict_proba(X.iloc[te])[:, 1]
        base[r, te] = y[tr].mean()
    return oof, base


def metrics(oof, y, idx):
    """Average over repeats of each metric computed on patient subset idx."""
    yy = y[idx]
    out = {"auc": [], "brier": [], "acc": []}
    for p in oof:
        pp = p[idx]
        out["auc"].append(roc_auc_score(yy, pp))
        out["brier"].append(brier_score_loss(yy, pp))
        out["acc"].append(accuracy_score(yy, pp >= 0.5))
    return {k: float(np.mean(v)) for k, v in out.items()}


def bootstrap(preds, y, B, seed, keys=("auc", "brier", "acc")):
    """preds: dict label -> oof array. Returns point, ci, and per-resample values."""
    rng = np.random.default_rng(seed)
    n = len(y)
    res = {lab: {k: [] for k in keys} for lab in preds}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for lab, oof in preds.items():
            m = metrics(oof, y, idx)
            for k in keys:
                res[lab][k].append(m[k])
    return {lab: {k: np.array(v) for k, v in d.items()} for lab, d in res.items()}


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cleveland.csv")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X, y = load(a.data)
    print(f"n={len(y)}, prevalence={y.mean():.3f}, repeats={a.repeats}")

    preds, base_oof = {}, None
    for name in ["LR", "RF", "XGB"]:
        for tag, drop in [("full", []), ("no_ca_thal", ["ca", "thal"])]:
            t = time.time()
            oof, base = run_oof(X, y, name, drop, a.repeats, a.seed)
            preds[f"{name}|{tag}"] = oof
            if base_oof is None:
                base_oof = base
            print(f"{name:3s} {tag:10s} done in {time.time()-t:5.0f}s", flush=True)
    preds["Baseline|prevalence"] = base_oof

    np.savez(out / "oof_predictions.npz", y=y, **{k.replace("|", "__"): v for k, v in preds.items()})

    boot = bootstrap(preds, y, a.boot, a.seed)
    all_idx = np.arange(len(y))
    rows = []
    for lab, oof in preds.items():
        m = metrics(oof, y, all_idx)
        model, tag = lab.split("|")
        rows.append({
            "model": model, "features": tag,
            "auc": m["auc"], "auc_ci": ci(boot[lab]["auc"]) if model != "Baseline" else None,
            "brier": m["brier"], "brier_ci": ci(boot[lab]["brier"]),
            "acc": m["acc"], "acc_ci": ci(boot[lab]["acc"]),
            # spread across the repeats themselves (pooled OOF per repeat)
            "auc_sd_over_repeats": float(np.std([roc_auc_score(y, p) for p in oof], ddof=1))
            if model != "Baseline" and a.repeats > 1 else None,
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(out / "metrics_table.csv", index=False)

    # paired differences (bootstrap on same resamples)
    diffs = []
    for name in ["LR", "RF", "XGB"]:
        for k in ["auc", "brier"]:
            d = boot[f"{name}|full"][k] - boot[f"{name}|no_ca_thal"][k]
            diffs.append({"comparison": f"{name}: full - no_ca_thal", "metric": k,
                          "diff": float(d.mean()), "ci": ci(d)})
    for k in ["auc", "brier"]:
        for A, B in [("XGB", "LR"), ("XGB", "RF"), ("RF", "LR")]:
            d = boot[f"{A}|full"][k] - boot[f"{B}|full"][k]
            diffs.append({"comparison": f"{A} - {B} (full features)", "metric": k,
                          "diff": float(d.mean()), "ci": ci(d)})
    for name in ["LR", "RF", "XGB"]:
        d = boot[f"{name}|full"]["brier"] - boot["Baseline|prevalence"]["brier"]
        diffs.append({"comparison": f"{name} - baseline (full features)", "metric": "brier",
                      "diff": float(d.mean()), "ci": ci(d)})
    pd.DataFrame(diffs).to_csv(out / "paired_differences.csv", index=False)
    json.dump({"metrics": rows, "differences": diffs}, open(out / "results.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print("\n=== METRICS (5x repeated nested CV, 95% bootstrap CI) ===")
    for r in rows:
        ac = f"AUC {r['auc']:.3f} {np.round(r['auc_ci'],3).tolist()}" if r["auc_ci"] else "AUC   -"
        print(f"{r['model']:8s} {r['features']:10s} {ac} | Brier {r['brier']:.3f} "
              f"{np.round(r['brier_ci'],3).tolist()} | Acc {r['acc']:.3f} {np.round(r['acc_ci'],3).tolist()}")
    print("\n=== PAIRED DIFFERENCES ===")
    for d in diffs:
        print(f"{d['comparison']:38s} {d['metric']:6s} {d['diff']:+.3f} {np.round(d['ci'],3).tolist()}")


if __name__ == "__main__":
    main()
