"""Single pre-specified evaluation on the held-out test set."""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import X_COLS, CHR, SPLIT_SEED, wilson

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--config", default=None)
a = ap.parse_args()
cfgf = a.config or os.path.join(a.data, "locked_config.json")
cfg = json.load(open(cfgf)); THR, K = cfg["uncertainty_threshold"], cfg["k_neighbors"]
F = pd.read_parquet(os.path.join(a.data, "features.parquet"))
tr, te = F.index[F["SPLIT"] == "train"], F.index[F["SPLIT"] == "test"]
if K > len(tr) // 2:
    K = max(5, len(tr) // 2); print(f"WARNING: small data, k reduced to {K} (smoke test only)")
Xtr, ytr = F.loc[tr, X_COLS], F.loc[tr, "OUTCOME"].astype(int).values
Xte, y = F.loc[te, X_COLS], F.loc[te, "OUTCOME"].astype(int).values
lrm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
coef = lrm.named_steps["logisticregression"].coef_[0]; w = np.abs(coef)
prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xtr)
Ztr, Zte = prep.transform(Xtr), prep.transform(Xte)
_, ite = NearestNeighbors(n_neighbors=K).fit(Ztr * w).kneighbors(Zte * w)
p_knn = ytr[ite].mean(axis=1)
_, ie = NearestNeighbors(n_neighbors=K).fit(Ztr).kneighbors(Zte)
p_eq = ytr[ie].mean(axis=1)
p_lr = lrm.predict_proba(Xte)[:, 1]
p_gb = HistGradientBoostingClassifier(random_state=SPLIT_SEED).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
flag = np.abs(p_knn - p_lr) >= THR
n = len(y); rng = np.random.default_rng(SPLIT_SEED); BS = [rng.integers(0, n, n) for _ in range(1000)]
def boot(fn):
    return np.nanpercentile([fn(s) for s in BS if y[s].min() != y[s].max()], [2.5, 97.5])
res = {"n": int(n), "events": int(y.sum())}
print(f"TEST: {n} patients, {y.sum()} outcomes ({y.mean():.1%})")
for name, p in [("Logistic regression", p_lr), ("Gradient boosting", p_gb), ("kNN equal weights", p_eq), ("kNN risk-aligned", p_knn)]:
    m = {k: (fn(y, p), *boot(lambda s: fn(y[s], p[s]))) for k, fn in
         [("AUROC", roc_auc_score), ("AUPRC", average_precision_score), ("Brier", brier_score_loss)]}
    res[name] = m
    print(f"{name:20s} " + " | ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}-{v[2]:.3f}]" for k, v in m.items()))
dc = boot(lambda s: roc_auc_score(y[s], p_knn[s]) - roc_auc_score(y[s], p_lr[s]))
print(f"AUROC diff kNN-LR {roc_auc_score(y, p_knn) - roc_auc_score(y, p_lr):+.3f} [{dc[0]:+.3f}, {dc[1]:+.3f}]")
lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
for name, p in [("LR", p_lr), ("kNN", p_knn)]:
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p).reshape(-1, 1), y)
    print(f"calibration {name}: mean pred {p.mean():.3f} vs obs {y.mean():.3f} | slope {m.coef_[0][0]:.2f} | intercept {m.intercept_[0]:.2f}")
oc = boot(lambda s: y[s][flag[s]].mean() - y[s][~flag[s]].mean())
print(f"flagged {flag.sum()} ({flag.mean():.1%}) | outcome {y[flag].mean():.1%} vs {y[~flag].mean():.1%} | diff CI [{oc[0]:.1%}, {oc[1]:.1%}]")
def cap(score, s, W):
    top = s[np.argsort(-score[s])[:int(round(W * len(s)))]]
    return y[top].sum() / max(y[s].sum(), 1)
for W in cfg["review_levels"]:
    for name, sc in [("LR", p_lr), ("kNN", p_knn), ("kNN+uncertain-first", p_knn + 10 * flag)]:
        c = np.percentile([cap(sc, s, W) for s in BS], [2.5, 97.5])
        print(f"review {W:.0%} {name:20s} caught {cap(sc, np.arange(n), W):.1%} [{c[0]:.1%}-{c[1]:.1%}]")
G = F.loc[te].copy()
G["RACE_G"] = G["RACE"].where(G["RACE"].isin(["white", "black"]), "other")
G["RURAL_G"] = np.where(G["RURAL"] == True, "rural", "urban")
sel = np.zeros(n, bool); sel[np.argsort(-(p_knn + 10 * flag))[:int(round(0.2 * n))]] = True
rows = []
for attr in ["RURAL_G", "GENDER", "RACE_G", "ETHNICITY", "INS_GROUP"]:
    for val in sorted(G[attr].dropna().unique()):
        mk = (G[attr] == val).values; yy = y[mk]; ok = 5 <= yy.sum() < len(yy)
        rows.append([attr, val, int(mk.sum()), int(yy.sum()), round(yy.mean(), 3),
                     round(roc_auc_score(yy, p_knn[mk]), 3) if ok else None, round(roc_auc_score(yy, p_lr[mk]), 3) if ok else None,
                     round(flag[mk].mean(), 3), round(y[mk & sel].sum() / max(yy.sum(), 1), 3), round(p_knn[mk].mean(), 3)])
fair = pd.DataFrame(rows, columns=["group", "value", "n", "events", "obs_rate", "AUROC_knn", "AUROC_lr", "flag_rate", "caught_20", "mean_pred"])
print(fair.to_string(index=False))
rtr, mainm, rte = (F.loc[tr, "RURAL"] == True).values, (F.loc[tr, "SOURCE"] == "main").values, (G["RURAL"] == True).values
for label, mk in [("with oversampling", np.ones(len(rtr), bool)), ("without oversampling", mainm)]:
    _, ii = NearestNeighbors(n_neighbors=K).fit((Ztr * w)[mk]).kneighbors(Zte * w)
    pp = ytr[mk][ii].mean(axis=1)
    print(f"{label}: pool {mk.sum()} | rural AUROC {roc_auc_score(y[rte], pp[rte]):.3f} | urban {roc_auc_score(y[~rte], pp[~rte]):.3f} | "
          f"rural share among rural patients' neighbors {np.median(rtr[mk][ii][rte].mean(axis=1)) * 100:.0f}%")
out = G[["PATIENT", "RURAL", "GENDER", "RACE", "ETHNICITY", "INS_GROUP"]].copy()
out["y"], out["p_knn"], out["p_lr"], out["p_gb"], out["p_eq"], out["flag"] = y, p_knn, p_lr, p_gb, p_eq, flag
out.to_parquet(os.path.join(a.data, "test_predictions.parquet"), index=False)
fair.to_csv(os.path.join(a.data, "fairness_test.csv"), index=False)
