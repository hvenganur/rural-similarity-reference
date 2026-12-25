"""Version 2 supplementary analysis: evidence quality by risk quintile, relevance caution rule, calibration tables.

Based on the s07_v2 setup: chronological, patient-disjoint design; logistic regression ranks, similarity supplies evidence.

Design: patients are split once into reference/validation/test groups (60/20/20, stratified by rurality).
Reference patients are indexed in 2023 (outcomes complete by 31 Dec 2024), validation patients in 2024, and
test patients in 2025, so every reference outcome is known before any test index visit.

  develop: fit on reference, choose k and recalibration on validation, write locked_config_v2.json
  test:    apply the locked configuration once to the test group; write results_v2.json, tables and figures
"""
import argparse, datetime, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cohort import patient_index, build
from common import X_COLS, wilson

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--rucc", required=True)
ap.add_argument("--mode", choices=["test"], default="test")
ap.add_argument("--config", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--group-seed", type=int, default=2028)
ap.add_argument("--ref-data", default=None, help="test mode: development data whose 2023 reference group supplies the locked models and evidence pool; all eligible 2025 patients in --data form the external test set")
a = ap.parse_args()
out = a.out or os.path.join(a.data, "v2")
os.makedirs(out, exist_ok=True)
MAJOR = ["DIABETES", "HYPERTENSION", "HEART_FAILURE", "CKD", "COPD"]
lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))

# ---------------------------------------------------------------- cohorts
def groups(data, years):
    pi = patient_index(data, a.rucc)
    tables = {}
    C = {y: build(data, pi, y, tables) for y in years}
    ids = pi[pi["RURAL"].notna()][["Id", "RURAL"]].copy()
    rng0 = np.random.default_rng(a.group_seed)
    ids["GROUP"] = ""
    for r, g in ids.groupby("RURAL"):
        u = rng0.random(len(g))
        ids.loc[g.index, "GROUP"] = np.where(u < 0.6, "reference", np.where(u < 0.8, "validation", "test"))
    return pi, C, dict(zip(ids["Id"], ids["GROUP"]))


external = a.mode == "test" and a.ref_data is not None
dev = a.ref_data if external else a.data
pi, C, grp = groups(dev, (2023, 2024, 2025) if not external else (2023,))
R = C[2023][C[2023]["PATIENT"].map(grp) == "reference"].reset_index(drop=True)
if external:
    pin, Cn, _ = groups(a.data, (2025,))
    V = R.iloc[:0]
    T = Cn[2025].reset_index(drop=True)
    flow = {"development_population": int(len(pi)), "reference_2023": int(len(R)),
            "external_population": int(len(pin)), "external_rural_population": int((pin["RURAL"] == True).sum()),
            "external_eligible_2025": int(len(T)),
            "outcome_rate": {"reference": round(R["OUTCOME"].mean(), 4), "test": round(T["OUTCOME"].mean(), 4)},
            "rural_share": {"reference": round(R["RURAL"].mean(), 4), "test": round(T["RURAL"].mean(), 4)}}
else:
    V = C[2024][C[2024]["PATIENT"].map(grp) == "validation"].reset_index(drop=True)
    T = C[2025][C[2025]["PATIENT"].map(grp) == "test"].reset_index(drop=True)
    flow = {"population": int(len(pi)), "rural_population": int((pi["RURAL"] == True).sum()),
            "eligible_2023": int(len(C[2023])), "eligible_2024": int(len(C[2024])), "eligible_2025": int(len(C[2025])),
            "reference_2023": int(len(R)), "validation_2024": int(len(V)), "test_2025": int(len(T)),
            "outcome_rate": {"reference": round(R["OUTCOME"].mean(), 4), "validation": round(V["OUTCOME"].mean(), 4),
                             "test": round(T["OUTCOME"].mean(), 4)},
            "rural_share": {"reference": round(R["RURAL"].mean(), 4), "validation": round(V["RURAL"].mean(), 4),
                            "test": round(T["RURAL"].mean(), 4)}}
print("FLOW", json.dumps(flow, indent=1))

Xr, yr = R[X_COLS], R["OUTCOME"].astype(int).values
lrm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xr, yr)
coef = lrm.named_steps["logisticregression"].coef_[0]
w = np.abs(coef)
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xr)
Zr = prep.transform(Xr) * w
gb = HistGradientBoostingClassifier(random_state=a.group_seed).fit(Xr, yr)


def knn(Z, k, Zref=Zr, yref=yr):
    d, i = NearestNeighbors(n_neighbors=k).fit(Zref).kneighbors(Z)
    return yref[i].mean(axis=1), i, d



# ---------------------------------------------------------------- supplementary analysis
cfg = json.load(open(a.config))
K = cfg["k_neighbors"]
if K >= len(R) // 2:
    K = max(5, len(R) // 3); print("WARNING: small data, k reduced to", K)
y = T["OUTCOME"].astype(int).values
Zt = prep.transform(T[X_COLS]) * w
p_lr = lrm.predict_proba(T[X_COLS])[:, 1]
p_knn, it, dt = knn(Zt, K)
rcp = cfg["recalibration"]
p_rc = 1 / (1 + np.exp(-(rcp["intercept"] + rcp["slope"] * lg(p_knn))))
same_profile = (R[MAJOR].values[it] == T[MAJOR].values[:, None, :]).all(axis=2).mean(axis=1)
age_gap = np.median(np.abs(R["AGE"].values[it] - T["AGE"].values[:, None]), axis=1)
same_er = ((R["PRIOR_ER"].values[it] > 0) == (T["PRIOR_ER"].values[:, None] > 0)).mean(axis=1)
# relevance caution rule, stated before this analysis was run:
# caution if fewer than half of the neighbors share the major-condition profile, OR the median age gap
# exceeds 15 years, OR fewer than half share the patient's prior-ER status (any vs none)
caution = (same_profile < 0.5) | (age_gap > 15) | (same_er < 0.5)
q = pd.qcut(p_lr, 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
tab = pd.DataFrame({"q": q, "profile": same_profile, "age_gap": age_gap, "same_er": same_er, "caution": caution,
                    "y": y, "p_lr": p_lr, "p_knn": p_knn}).groupby("q", observed=True).agg(
    n=("y", "size"), mean_lr=("p_lr", "mean"), mean_knn=("p_knn", "mean"), observed=("y", "mean"),
    profile_median=("profile", "median"), age_gap_median=("age_gap", "median"),
    same_er_median=("same_er", "median"), caution_share=("caution", "mean")).round(4)
print("EVIDENCE QUALITY BY LOGISTIC-RISK QUINTILE (external test)")
print(tab.to_string())
print(f"\nCaution rule: {caution.sum()} of {len(y)} patients ({caution.mean():.1%}) | outcome rate with caution "
      f"{y[caution].mean():.3f} vs without {y[~caution].mean():.3f}")
print("Uncertainty threshold (secondary):", round(cfg["uncertainty_threshold_secondary"], 4))
cal = {}
for name, p in [("Logistic regression", p_lr), ("kNN recalibrated", p_rc), ("kNN raw", p_knn)]:
    qq = pd.qcut(p, 5, duplicates="drop")
    cal[name] = pd.DataFrame({"p": p, "y": y}).groupby(qq, observed=True).agg(
        n=("y", "size"), pred=("p", "mean"), obs=("y", "mean")).round(4).values.tolist()
    print(f"calibration quintiles {name}: {cal[name]}")
outj = {"k": K, "tau": cfg["uncertainty_threshold_secondary"], "recalibration": rcp,
        "quintiles": tab.reset_index().astype({"q": str}).to_dict(orient="records"),
        "caution": {"n": int(caution.sum()), "share": float(caution.mean()),
                    "outcome_caution": float(y[caution].mean()) if caution.any() else None,
                    "outcome_no_caution": float(y[~caution].mean())},
        "calibration_quintiles": cal}
json.dump(outj, open(os.path.join(out, "evidence_quintiles.json"), "w"), indent=2)
print("\nSaved evidence_quintiles.json in", out)
