"""
Parity checks for MediRisk-AI.

A. Serving parity: for every complete row of the UCI Cleveland data, compare
   the probability returned by the FastAPI /predict endpoint with the
   probability from running the saved preprocessor + saved XGBoost booster
   directly (this is what the training notebook does at inference time).
B. Coding parity: report which values the API/UI accepts that the saved
   preprocessor has never seen (UCI coding vs UI coding), and how often the
   UI's documented coding changes the prediction versus the correct UCI coding.
C. Held-out check: AUC / Brier of the deployed model on the 61-row stratified
   test split (test_size=0.2, random_state=42), against a prevalence baseline.

Usage:
    python test_parity.py --data cleveland.csv
"""
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi.testclient import TestClient
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

import backend.main as api

COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATS = COLS[:-1]


def direct_proba(pre, booster, df):
    return booster.predict(xgb.DMatrix(pre.transform(df[FEATS])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cleveland.csv")
    a = ap.parse_args()

    d = pd.read_csv(a.data, header=None, names=COLS, na_values="?")
    y_all = (d["num"] > 0).astype(int)

    pre = joblib.load(api.PREPROCESSOR_PATH)
    booster = xgb.Booster()
    booster.load_model(str(api.XGB_MODEL_PATH))

    # do not pollute the repo's predictions.json
    api.JSON_PATH = Path(tempfile.mkdtemp()) / "predictions.json"
    client = TestClient(api.app)

    # ---------- A. serving parity on complete rows --------------------------
    comp = d.dropna().reset_index(drop=True)
    direct = direct_proba(pre, booster, comp)
    served = []
    for _, r in comp.iterrows():
        payload = {k: (float(r[k]) if k in ["age", "trestbps", "chol", "thalach", "oldpeak"]
                       else int(r[k])) for k in FEATS}
        resp = client.post("/predict", json=payload)
        served.append(resp.json().get("risk_probability") if resp.status_code == 200
                      else ("HTTP %d" % resp.status_code))
    ok_rows = [i for i, s in enumerate(served) if not isinstance(s, str)]
    rejected = [(i, served[i]) for i in range(len(served)) if isinstance(served[i], str)]
    diff = np.abs(np.array([served[i] for i in ok_rows]) - np.round(direct[ok_rows], 4))
    print("=== A. Serving parity (API vs direct saved-artifact inference), raw UCI coding ===")
    print(f"rows tested: {len(comp)}, API accepted: {len(ok_rows)}, "
          f"API rejected (schema): {len(rejected)}")
    if rejected:
        # which columns break the schema
        print("  rejected-row feature ranges: cp", comp.loc[[i for i, _ in rejected], 'cp'].unique(),
              "slope", comp.loc[[i for i, _ in rejected], 'slope'].unique(),
              "thal", comp.loc[[i for i, _ in rejected], 'thal'].unique())
    print(f"max |API - direct| on accepted rows: {diff.max():.6f}  "
          f"(prob. rounded to 4 dp in API)")

    # ---------- B. coding parity -------------------------------------------
    enc = pre.named_transformers_["cat"].named_steps["encoder"]
    cats = dict(zip(["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
                    [list(map(float, c)) for c in enc.categories_]))
    ui = {"cp": [0, 1, 2, 3], "slope": [0, 1, 2], "ca": [0, 1, 2, 3], "thal": [0, 1, 2, 3]}
    print("\n=== B. Coding parity: what the UI/API sends vs what the model was fitted on ===")
    unseen_total = 0
    for k, vals in ui.items():
        unseen = [v for v in vals if float(v) not in cats[k]]
        print(f"{k:6s} model-fitted categories {cats[k]} | UI/API values {vals} | "
              f"unseen by model: {unseen}")
        unseen_total += len(unseen)

    # Map the UI coding to the model's coding (UI cp0..3 -> UCI 1..4, slope0..2 -> 1..3,
    # thal 1/2/3 (fixed/normal/reversible) -> 6/3/7) and measure the effect.
    ui_to_uci = {"cp": {0: 1, 1: 2, 2: 3, 3: 4}, "slope": {0: 1, 1: 2, 2: 3},
                 "thal": {1: 6, 2: 3, 3: 7}}
    # Build the same patients in UI coding, then compare "as-sent" vs "correctly mapped".
    inv = {k: {v: kk for kk, v in m.items()} for k, m in ui_to_uci.items()}
    ui_df = comp.copy()
    for k in ["cp", "slope", "thal"]:
        ui_df[k] = ui_df[k].astype(int).map(inv[k])
    ui_df = ui_df.dropna().astype({"cp": int, "slope": int, "thal": int}).reset_index(drop=True)
    as_sent, mapped = [], []
    for _, r in ui_df.iterrows():
        payload = {k: (float(r[k]) if k in ["age", "trestbps", "chol", "thalach", "oldpeak"]
                       else int(r[k])) for k in FEATS}
        as_sent.append(client.post("/predict", json=payload).json()["risk_probability"])
        fixed = r.copy()
        for k in ["cp", "slope", "thal"]:
            fixed[k] = ui_to_uci[k][int(r[k])]
        mapped.append(float(booster.predict(xgb.DMatrix(pre.transform(pd.DataFrame([fixed])[FEATS])))[0]))
    as_sent, mapped = np.array(as_sent), np.array(mapped)
    flip = int(((as_sent >= .5) != (mapped >= .5)).sum())
    print(f"\nPatients re-expressed in the UI's documented coding (n={len(ui_df)}), sent to the API as-is "
          f"vs. correctly mapped to the model's coding:")
    print(f"  mean |prob difference| = {np.abs(as_sent-mapped).mean():.3f}, "
          f"max = {np.abs(as_sent-mapped).max():.3f}")
    print(f"  prediction (>=0.5) changes for {flip} / {len(ui_df)} patients "
          f"({100*flip/len(ui_df):.1f}%)")
    y_ui = (comp["num"] > 0).astype(int).to_numpy()
    if len(y_ui) == len(ui_df):
        print(f"  AUC as-sent  {roc_auc_score(y_ui, as_sent):.3f} | AUC correctly mapped "
              f"{roc_auc_score(y_ui, mapped):.3f} (in-sample for 242 of the 297 rows)")

    # ---------- C. held-out check ------------------------------------------
    X = d[FEATS]
    y = y_all
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    p = direct_proba(pre, booster, Xte)
    print("\n=== C. Deployed model on the 61-row stratified test split (random_state=42) ===")
    print(f"n_test={len(yte)}  AUC={roc_auc_score(yte, p):.3f}  Brier={brier_score_loss(yte, p):.3f}  "
          f"prevalence-baseline Brier={brier_score_loss(yte, np.full(len(yte), ytr.mean())):.3f}")
    print("(Note: the pickled model was fitted on the 242-row training split, so this is a true hold-out.)")


if __name__ == "__main__":
    main()
