"""Version 2 study: chronological, patient-disjoint design; logistic regression ranks, similarity supplies evidence.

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
ap.add_argument("--mode", choices=["develop", "test"], required=True)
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


# ---------------------------------------------------------------- develop
if a.mode == "develop":
    yv = V["OUTCOME"].astype(int).values
    Zv = prep.transform(V[X_COLS]) * w
    p_lr = lrm.predict_proba(V[X_COLS])[:, 1]
    print(f"\nVALIDATION 2024 (n={len(V)}, events={yv.sum()})  LR AUROC {roc_auc_score(yv, p_lr):.3f} | "
          f"GB AUROC {roc_auc_score(yv, gb.predict_proba(V[X_COLS])[:, 1]):.3f}")
    res = {}
    for k in [25, 50, 100, 200]:
        if k >= len(R):
            continue
        p, _, _ = knn(Zv, k)
        res[k] = roc_auc_score(yv, p)
        print(f"  risk-aligned kNN k={k:3d} AUROC {res[k]:.3f}")
    kbest = max(res, key=res.get)
    p, _, _ = knn(Zv, kbest)
    rc = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p).reshape(-1, 1), yv)
    cfg = {"version": 2, "locked_on": str(datetime.datetime.now()), "design": "reference 2023 / validation 2024 / test 2025, patient-disjoint",
           "group_seed": a.group_seed, "features": X_COLS, "excluded_from_inputs": ["RACE", "ETHNICITY", "INSURANCE", "RURAL"],
           "ranking": "logistic regression probability", "evidence": "k most similar reference patients, |coef|-weighted",
           "k_neighbors": int(kbest), "recalibration": {"intercept": float(rc.intercept_[0]), "slope": float(rc.coef_[0][0])},
           "uncertainty_threshold_secondary": float(np.quantile(np.abs(p - p_lr), 0.9)),
           "review_levels": [0.1, 0.2, 0.3], "test_set": "NOT YET USED"}
    json.dump(cfg, open(os.path.join(out, "locked_config_v2.json"), "w"), indent=2)
    json.dump(flow, open(os.path.join(out, "flow_develop.json"), "w"), indent=2)
    print("\nlocked_config_v2.json written: k =", kbest, "| recalibration", cfg["recalibration"])
    raise SystemExit

# ---------------------------------------------------------------- test
cfg = json.load(open(a.config or os.path.join(out, "locked_config_v2.json")))
K = cfg["k_neighbors"]
if K >= len(R) // 2:
    K = max(5, len(R) // 3); print("WARNING: small data, k reduced to", K)
y = T["OUTCOME"].astype(int).values
n = len(y)
Zt = prep.transform(T[X_COLS]) * w
p_lr = lrm.predict_proba(T[X_COLS])[:, 1]
p_gb = gb.predict_proba(T[X_COLS])[:, 1]
p_knn, it, dt = knn(Zt, K)
Zr_eq = prep.transform(Xr)
p_eq, _, _ = knn(prep.transform(T[X_COLS]), K, Zr_eq, yr)
rcp = cfg["recalibration"]
p_rc = 1 / (1 + np.exp(-(rcp["intercept"] + rcp["slope"] * lg(p_knn))))
flag = np.abs(p_knn - p_lr) >= cfg["uncertainty_threshold_secondary"]
rng = np.random.default_rng(a.group_seed)
BS = [rng.integers(0, n, n) for _ in range(1000)]
ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
ok = [s for s in BS if y[s].min() != y[s].max()]
R2 = {"flow": flow, "config": cfg, "external": external, "n": n, "events": int(y.sum())}
print(f"\n{'EXTERNAL ' if external else ''}TEST 2025: {n} patients, {y.sum()} outcomes ({y.mean():.1%})")

R2["discrimination"] = {}
for name, p in [("Logistic regression", p_lr), ("Gradient boosting", p_gb), ("kNN equal weights", p_eq), ("kNN risk-aligned", p_knn)]:
    m = {}
    for mname, fn in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score), ("Brier", brier_score_loss)]:
        pp = p_rc if (mname == "Brier" and name == "kNN risk-aligned") else p
        m[mname] = [float(fn(y, pp))] + ci([fn(y[s], pp[s]) for s in ok])
    R2["discrimination"][name] = m
    print(f"{name:20s} " + " | ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}-{v[2]:.3f}]" for k, v in m.items()))
dd = [roc_auc_score(y[s], p_knn[s]) - roc_auc_score(y[s], p_lr[s]) for s in ok]
R2["auroc_diff_knn_minus_lr"] = [float(roc_auc_score(y, p_knn) - roc_auc_score(y, p_lr))] + ci(dd)
print("AUROC diff kNN-LR %+.3f [%+.3f, %+.3f]" % tuple(R2["auroc_diff_knn_minus_lr"]))

R2["calibration"] = {}
for name, p in [("Logistic regression", p_lr), ("kNN raw", p_knn), ("kNN recalibrated", p_rc)]:
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p).reshape(-1, 1), y)
    q = pd.qcut(p, 5, duplicates="drop")
    tab = pd.DataFrame({"p": p, "y": y}).groupby(q, observed=True).agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean"))
    R2["calibration"][name] = {"mean_pred": float(p.mean()), "observed": float(y.mean()), "slope": float(m.coef_[0][0]),
                               "intercept": float(m.intercept_[0]), "quintiles": tab.round(4).values.tolist()}
    print(f"calibration {name:18s} mean {p.mean():.3f} vs {y.mean():.3f} | slope {m.coef_[0][0]:.2f} | intercept {m.intercept_[0]:.2f}")


def cap(score, s, W):
    top = s[np.argsort(-score[s])[:int(round(W * len(s)))]]
    return y[top].sum() / max(y[s].sum(), 1)


R2["review"] = {}
for W in cfg["review_levels"]:
    for name, sc in [("LR ranking (primary)", p_lr), ("kNN ranking", p_knn), ("uncertain-first", p_knn + 10 * flag)]:
        v = [float(cap(sc, np.arange(n), W))] + ci([cap(sc, s, W) for s in BS])
        R2["review"][f"{name}@{W}"] = v
        print(f"review {W:.0%} {name:22s} caught {v[0]:.1%} [{v[1]:.1%}-{v[2]:.1%}]")

try:
    import statsmodels.api as sm
    mm = sm.Logit(y, sm.add_constant(np.column_stack([lg(p_lr), flag.astype(int)]))).fit(disp=0)
    orr = [float(np.exp(mm.params[2]))] + [float(x) for x in np.exp(mm.conf_int()[2])] + [float(mm.pvalues[2])]
except Exception as e:
    orr = [None, None, None, None]
R2["flag_secondary"] = {"n_flagged": int(flag.sum()), "rate": float(flag.mean()),
                        "outcome_flagged": float(y[flag].mean()) if flag.any() else None,
                        "outcome_unflagged": float(y[~flag].mean()),
                        "knn_lower_than_lr": int((flag & (p_knn < p_lr)).sum()),
                        "adjusted_or_ci_p": orr}
print("flag (secondary):", R2["flag_secondary"])

# evidence quality ------------------------------------------------
Rm = R[MAJOR].values
Tm = T[MAJOR].values
same_profile = (Rm[it] == Tm[:, None, :]).all(axis=2).mean(axis=1)
age_diff = np.abs(R["AGE"].values[it] - T["AGE"].values[:, None])
same_er = ((R["PRIOR_ER"].values[it] > 0) == (T["PRIOR_ER"].values[:, None] > 0)).mean(axis=1)
rr = R["RURAL"].values.astype(bool)
rt = T["RURAL"].values.astype(bool)
top20 = np.zeros(n, bool); top20[np.argsort(-p_lr)[:int(round(0.2 * n))]] = True
stab_j, stab_sd = [], []
base = [set(r) for r in it]
ests = []
for b in range(20):
    sidx = np.unique(rng.integers(0, len(R), len(R)))
    _, ib = NearestNeighbors(n_neighbors=min(K, len(sidx) - 1)).fit(Zr[sidx]).kneighbors(Zt)
    ib = sidx[ib]
    stab_j.append([len(base[j] & set(ib[j])) / len(base[j] | set(ib[j])) for j in range(n)])
    ests.append(yr[ib].mean(axis=1))
from scipy.stats import spearmanr
kn_top = np.zeros(n, bool); kn_top[np.argsort(-p_knn)[:int(round(0.2 * n))]] = True
R2["evidence"] = {
    "same_major_condition_profile": [float(np.median(same_profile)), float(np.median(same_profile[top20]))],
    "median_abs_age_diff_years": [float(np.median(age_diff)), float(np.median(age_diff[top20]))],
    "same_prior_er_status": [float(np.median(same_er)), float(np.median(same_er[top20]))],
    "rural_share_neighbors_of_rural": float(np.median(rr[it][rt].mean(axis=1))) if rt.any() else None,
    "stability_jaccard_median": float(np.median(np.mean(stab_j, axis=0))),
    "stability_estimate_sd_median": float(np.median(np.std(ests, axis=0))),
    "spearman_knn_lr": float(spearmanr(p_knn, p_lr).correlation),
    "top20_overlap_knn_lr": float((top20 & kn_top).sum() / top20.sum()),
}
print("evidence quality [all, top-20% by LR]:", json.dumps(R2["evidence"], indent=1))

# subgroups -------------------------------------------------------
G = T.copy()
G["RACE_G"] = G["RACE"].where(G["RACE"].isin(["white", "black"]), "other")
G["RURAL_G"] = np.where(G["RURAL"] == True, "rural", "urban")
rows = []
for attr in ["RURAL_G", "GENDER", "RACE_G", "ETHNICITY", "INS_GROUP"]:
    for val in sorted(G[attr].dropna().unique()):
        mk = (G[attr] == val).values
        yy = y[mk]
        row = [attr, val, int(mk.sum()), int(yy.sum())]
        for p in (p_lr, p_knn):
            if 5 <= yy.sum() < len(yy):
                sub = np.where(mk)[0]
                bs = [roc_auc_score(yy[s], p[sub][s]) for s in (rng.integers(0, len(sub), len(sub)) for _ in range(500))
                      if yy[s].min() != yy[s].max()]
                row += [round(roc_auc_score(yy, p[mk]), 3), round(np.percentile(bs, 2.5), 3), round(np.percentile(bs, 97.5), 3)]
            else:
                row += [None, None, None]
        row += [round(y[mk & top20].sum() / max(yy.sum(), 1), 3), round(p_rc[mk].mean(), 3), round(yy.mean(), 3)]
        rows.append(row)
fair = pd.DataFrame(rows, columns=["group", "value", "n", "events", "AUROC_LR", "LR_lo", "LR_hi", "AUROC_kNN", "kNN_lo",
                                   "kNN_hi", "caught20_LR", "mean_pred_recal", "obs_rate"])
fair.to_csv(os.path.join(out, "fairness_v2.csv"), index=False)
print(fair.to_string(index=False))

# rural oversampling ablation -------------------------------------
mainm = (R["SOURCE"] == "main").values
abl = {}
for label, mk in [("with", np.ones(len(R), bool)), ("without", mainm)]:
    pp, ii, _ = knn(Zt, min(K, mk.sum() - 1), Zr[mk], yr[mk])
    abl[label] = {"pool": int(mk.sum()), "rural_auroc": float(roc_auc_score(y[rt], pp[rt])),
                  "urban_auroc": float(roc_auc_score(y[~rt], pp[~rt])),
                  "rural_share_neighbors_of_rural": float(np.median(rr[mk][ii][rt].mean(axis=1)))}
R2["ablation_oversampling"] = abl
print("ablation:", abl)

# examples --------------------------------------------------------
ex = []
order = np.argsort(-p_lr)
for lab, i in [("highest LR risk", order[0]), ("20th percentile from top", order[int(0.2 * n)]), ("lowest LR risk", order[-1])]:
    e = int(yr[it[i]].sum()); lo, hi = wilson(e, K)
    ex.append({"label": lab, "age": float(T["AGE"][i]), "sex": T["GENDER"][i], "conditions": [c for c in MAJOR if T[c][i] == 1],
               "prior_er": int(T["PRIOR_ER"][i]), "lr_risk": float(p_lr[i]), "neighbors_with_outcome": e, "k": K,
               "wilson": [float(lo), float(hi)], "neighbor_median_age": float(np.median(R["AGE"].values[it[i]])),
               "neighbor_same_profile": float(same_profile[i]), "outcome": int(y[i])})
R2["examples"] = ex
print("examples:", json.dumps(ex, indent=1))

cfg["test_set"] = "USED ONCE on " + str(datetime.datetime.now())
json.dump(cfg, open(os.path.join(out, "locked_config_v2_used.json"), "w"), indent=2)
json.dump(R2, open(os.path.join(out, "results_v2.json"), "w"), indent=2, default=str)
pd.DataFrame({"PATIENT": T["PATIENT"], "y": y, "p_lr": p_lr, "p_knn": p_knn, "p_knn_recal": p_rc, "p_gb": p_gb,
              "p_eq": p_eq, "flag": flag}).to_parquet(os.path.join(out, "test_predictions_v2.parquet"), index=False)
print("\nSaved results_v2.json, fairness_v2.csv, test_predictions_v2.parquet in", out)
