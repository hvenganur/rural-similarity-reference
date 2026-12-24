"""Development on the validation set: baselines, risk-aligned similarity, abstention analysis; writes locked_config.json."""
import argparse, datetime, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import X_COLS, K, SPLIT_SEED

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
a = ap.parse_args()
F = pd.read_parquet(os.path.join(a.data, "features.parquet"))
tr, va = F.index[F["SPLIT"] == "train"], F.index[F["SPLIT"] == "validation"]
Xtr, ytr = F.loc[tr, X_COLS], F.loc[tr, "OUTCOME"].astype(int).values
Xva, yv = F.loc[va, X_COLS], F.loc[va, "OUTCOME"].astype(int).values
rural = (F.loc[va, "RURAL"] == True).values

lrm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
gb = HistGradientBoostingClassifier(random_state=SPLIT_SEED).fit(Xtr, ytr)
p_lr, p_gb = lrm.predict_proba(Xva)[:, 1], gb.predict_proba(Xva)[:, 1]
coef = lrm.named_steps["logisticregression"].coef_[0]
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xtr)
Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)
print("VALIDATION  LR AUROC %.3f | GB AUROC %.3f" % (roc_auc_score(yv, p_lr), roc_auc_score(yv, p_gb)))
print("Top coefficients:\n", pd.Series(coef, index=X_COLS).sort_values(key=abs, ascending=False).head(8).round(3).to_string())

NMAX = min(400, len(Ztr) - 1)
KK = min(K, NMAX)
if KK < K:
    print(f"WARNING: small data, k reduced to {KK} (smoke test only)")
for wname, w in [("equal", np.ones_like(coef)), ("|coef|", np.abs(coef)), ("coef^2", coef ** 2)]:
    _, ii = NearestNeighbors(n_neighbors=NMAX).fit(Ztr * w).kneighbors(Zva * w)
    for k in [k for k in [25, 50, 100, 200, 400] if k <= NMAX]:
        pr = ytr[ii[:, :k]].mean(axis=1)
        print(f"{wname:7s} k={k:3d} AUROC {roc_auc_score(yv, pr):.3f} | AUPRC {average_precision_score(yv, pr):.3f} | Brier {brier_score_loss(yv, pr):.3f}")

w = np.abs(coef)
nn = NearestNeighbors(n_neighbors=KK + 1).fit(Ztr * w)
dtr, _ = nn.kneighbors(Ztr * w)
R = np.median(dtr[:, KK])
_, ri = nn.radius_neighbors(Zva * w, radius=R)
n_sim = np.array([len(i) for i in ri])
ev = np.array([ytr[i].sum() for i in ri])
p_rad = np.where(n_sim > 0, ev / np.maximum(n_sim, 1), np.nan)
rng = np.random.default_rng(SPLIT_SEED)
print(f"\nRadius R={R:.3f}, median similar patients {int(np.median(n_sim))}")
okidx = np.where(n_sim > 0)[0]
for nmin in [1, 10, 20, 30, 50, 75, 100]:
    ans = n_sim >= nmin
    if ans.sum() < 30 or len(set(yv[ans])) < 2:
        continue
    rnd = np.mean([roc_auc_score(yv[s], p_rad[s]) for s in (rng.choice(okidx, size=min(ans.sum(), len(okidx)), replace=False) for _ in range(200))])
    print(f"n_min {nmin:3d}: coverage {ans.mean():.2f} | AUROC answered {roc_auc_score(yv[ans], p_rad[ans]):.3f} | random {rnd:.3f}")

d100, i100 = NearestNeighbors(n_neighbors=KK).fit(Ztr * w).kneighbors(Zva * w)
p_knn = ytr[i100].mean(axis=1)
atyp, disagree = d100.mean(axis=1), np.abs(p_knn - p_lr)
print()
for cover in [0.9, 0.8, 0.7]:
    for rule, score in [("atypical", atyp), ("disagree", disagree), ("random", rng.random(len(yv)))]:
        ans = score <= np.quantile(score, cover)
        print(f"{rule:9s} {cover:.1f} | AUROC ans {roc_auc_score(yv[ans], p_knn[ans]):.3f} | outcome ans/abstained {yv[ans].mean():.3f}/{yv[~ans].mean():.3f} | rural cover {ans[rural].mean():.2f}")

cfg = {"locked_on": str(datetime.datetime.now()), "features": X_COLS,
       "excluded_from_inputs": ["RACE", "ETHNICITY", "INSURANCE", "RURAL"],
       "similarity": "standardized features weighted by |logistic regression coefficient| (train only)",
       "k_neighbors": K, "uncertainty_threshold": float(np.quantile(disagree, 0.9)),
       "policy": "uncertain-first priority review, then highest kNN risk", "review_levels": [0.1, 0.2, 0.3],
       "split_seed": SPLIT_SEED, "test_set": "NOT YET USED"}
json.dump(cfg, open(os.path.join(a.data, "locked_config.json"), "w"), indent=2)
print("\nlocked_config.json written; threshold", round(cfg["uncertainty_threshold"], 4))
