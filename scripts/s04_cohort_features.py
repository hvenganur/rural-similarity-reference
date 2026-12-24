"""Rurality index, cohort (index = first 2025 clinic visit), 12-month outcome, features, and 60/20/20 split."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from common import load, rucc_maps, classify_rurality, CHRONIC_RX, CHR, LABS, LABCOLS, SPLIT_SEED

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--rucc", required=True)
ap.add_argument("--split-file", default=None, help="CSV with PATIENT,SPLIT to reproduce the published split exactly")
a = ap.parse_args()
f2r, n2r = rucc_maps(a.rucc)

# patient index with rurality and source
pp = []
for sub, label in [("main", "main"), ("rural", "rural_oversample")]:
    f = os.path.join(a.data, "parquet", sub, "patients.parquet")
    if os.path.exists(f):
        x = classify_rurality(pd.read_parquet(f), f2r, n2r); x["SOURCE"] = label; pp.append(x)
pi = pd.concat(pp, ignore_index=True)
print("patients:", len(pi), "| match:", pi["MATCH"].value_counts().to_dict())
print(pi.groupby("SOURCE")["RURAL"].value_counts(dropna=False).to_string())
pi[["Id", "SOURCE", "COUNTY", "FIPS5", "RUCC_2023", "MATCH", "RURAL"]].to_csv(os.path.join(a.data, "patient_index.csv"), index=False)

pat = pi[["Id", "BIRTHDATE", "DEATHDATE", "GENDER", "RACE", "ETHNICITY"]].copy()
pat["BIRTHDATE"] = pd.to_datetime(pat["BIRTHDATE"], utc=True)
pat["DEATHDATE"] = pd.to_datetime(pat["DEATHDATE"], utc=True, errors="coerce")
enc = load(a.data, "encounters", ["Id", "PATIENT", "START", "ENCOUNTERCLASS", "PAYER"])
con = load(a.data, "conditions", ["PATIENT", "START", "DESCRIPTION"])
enc["START"] = pd.to_datetime(enc["START"], utc=True)
con["START"] = pd.to_datetime(con["START"], utc=True)
D365 = pd.Timedelta(days=365)

first_dx = con[con["DESCRIPTION"].str.lower().str.contains(CHRONIC_RX, regex=True)].groupby("PATIENT")["START"].min().rename("FIRST_DX")
Y0, Y1 = pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")
clinic = enc[enc["ENCOUNTERCLASS"].isin(["ambulatory", "wellness", "outpatient"]) & (enc["START"] >= Y0) & (enc["START"] < Y1)]
clinic = clinic.merge(first_dx, left_on="PATIENT", right_index=True)
clinic = clinic[clinic["FIRST_DX"] <= clinic["START"]]
idx = (clinic.sort_values("START").groupby("PATIENT").first().reset_index()[["PATIENT", "Id", "START"]]
       .rename(columns={"Id": "INDEX_ENC", "START": "INDEX_DATE"}))
coh = idx.merge(pat, left_on="PATIENT", right_on="Id").drop(columns="Id")
coh["AGE"] = (coh["INDEX_DATE"] - coh["BIRTHDATE"]).dt.days / 365.25
coh = coh[(coh["AGE"] >= 18) & (coh["DEATHDATE"].isna() | (coh["DEATHDATE"] > coh["INDEX_DATE"]))]
acute = enc[enc["ENCOUNTERCLASS"].isin(["emergency", "inpatient"])][["PATIENT", "START"]].merge(coh[["PATIENT", "INDEX_DATE"]], on="PATIENT")
acute = acute[(acute["START"] > acute["INDEX_DATE"]) & (acute["START"] <= acute["INDEX_DATE"] + D365)]
coh["ER_HOSP_12M"] = coh["PATIENT"].isin(acute["PATIENT"])
coh["DEATH_12M"] = coh["DEATHDATE"].notna() & (coh["DEATHDATE"] <= coh["INDEX_DATE"] + D365)
coh["OUTCOME"] = coh["ER_HOSP_12M"] | coh["DEATH_12M"]
coh = coh.merge(pi[["Id", "SOURCE", "COUNTY", "RUCC_2023", "RURAL"]], left_on="PATIENT", right_on="Id").drop(columns="Id")
if coh["RURAL"].isna().any():
    print("dropping", int(coh["RURAL"].isna().sum()), "cohort patients without a rurality code")
    coh = coh[coh["RURAL"].notna()]
coh["RURAL"] = coh["RURAL"].astype(bool)
print("cohort:", len(coh), "| outcome rate:", round(coh["OUTCOME"].mean(), 3))

F = coh.copy()
pay = load(a.data, "payers", ["Id", "NAME"]).drop_duplicates("Id").rename(columns={"Id": "PAYER", "NAME": "PAYER_NAME"})
F = F.merge(enc[["Id", "PAYER"]].rename(columns={"Id": "INDEX_ENC"}), on="INDEX_ENC", how="left").merge(pay, on="PAYER", how="left")
def ins(n):
    n = str(n).lower()
    if "dual" in n: return "Dual"
    if "medicare" in n: return "Medicare"
    if "medicaid" in n: return "Medicaid"
    if "no_insurance" in n or "no insurance" in n: return "Uninsured"
    if n in ("nan", "none", ""): return "Unknown"
    return "Private"
F["INSURANCE"] = F["PAYER_NAME"].map(ins)
F["INS_GROUP"] = F["INSURANCE"].replace({"Uninsured": "Low-access", "Medicaid": "Low-access", "Dual": "Low-access"})

cp = con.merge(F[["PATIENT", "INDEX_DATE"]], on="PATIENT"); cp = cp[cp["START"] <= cp["INDEX_DATE"]]
dl = cp["DESCRIPTION"].str.lower()
for k, rx in CHR.items():
    F[k] = F["PATIENT"].isin(cp.loc[dl.str.contains(rx, regex=True), "PATIENT"]).astype(int)
dis = cp[dl.str.contains(r"\(disorder\)", regex=True)]
F["N_DISORDERS"] = F["PATIENT"].map(dis.groupby("PATIENT")["DESCRIPTION"].nunique()).fillna(0).astype(int)

ep = enc.merge(F[["PATIENT", "INDEX_DATE"]], on="PATIENT")
ep = ep[(ep["START"] < ep["INDEX_DATE"]) & (ep["START"] >= ep["INDEX_DATE"] - D365)]
for name, cls in [("PRIOR_ER", ["emergency"]), ("PRIOR_INPATIENT", ["inpatient"]), ("PRIOR_CLINIC", ["ambulatory", "wellness", "outpatient"])]:
    F[name] = F["PATIENT"].map(ep[ep["ENCOUNTERCLASS"].isin(cls)].groupby("PATIENT").size()).fillna(0).astype(int)

code2name = {c: k for k, v in LABS.items() for c in v}
obs = load(a.data, "observations", ["DATE", "PATIENT", "CODE", "VALUE"], filters=[("CODE", "in", list(code2name))])
obs = obs[obs["PATIENT"].isin(F["PATIENT"])].copy()
obs["DATE"] = pd.to_datetime(obs["DATE"], utc=True)
obs["VALUE"] = pd.to_numeric(obs["VALUE"], errors="coerce")
obs["NAME"] = obs["CODE"].map(code2name)
obs = obs.merge(F[["PATIENT", "INDEX_DATE"]], on="PATIENT")
obs = obs[(obs["DATE"] <= obs["INDEX_DATE"]) & (obs["DATE"] >= obs["INDEX_DATE"] - 3 * D365)]
last = obs.sort_values("DATE").groupby(["PATIENT", "NAME"])["VALUE"].last().unstack()
for c in LABCOLS:
    if c not in last.columns:
        last[c] = np.nan
F = F.merge(last[LABCOLS], left_on="PATIENT", right_index=True, how="left")

med = load(a.data, "medications", ["PATIENT", "START", "STOP", "DESCRIPTION"])
med = med[med["PATIENT"].isin(F["PATIENT"])].copy()
med["START"] = pd.to_datetime(med["START"], utc=True)
med["STOP"] = pd.to_datetime(med["STOP"], utc=True, errors="coerce")
med = med.merge(F[["PATIENT", "INDEX_DATE"]], on="PATIENT")
act = med[(med["START"] <= med["INDEX_DATE"]) & (med["STOP"].isna() | (med["STOP"] > med["INDEX_DATE"]))]
F["N_ACTIVE_MEDS"] = F["PATIENT"].map(act.groupby("PATIENT")["DESCRIPTION"].nunique()).fillna(0).astype(int)
F["INSULIN"] = F["PATIENT"].isin(act.loc[act["DESCRIPTION"].str.lower().str.contains("insulin"), "PATIENT"]).astype(int)
F["MALE"] = (F["GENDER"] == "M").astype(int)
for c in LABCOLS:
    F[c + "_MISSING"] = F[c].isna().astype(int)

if a.split_file:
    sp = pd.read_csv(a.split_file)
    F = F.merge(sp[["PATIENT", "SPLIT"]], on="PATIENT", how="left")
    print("split from file; unmatched:", int(F["SPLIT"].isna().sum()))
else:
    F = F.sort_values("PATIENT").reset_index(drop=True)
    strat = F["OUTCOME"].astype(int).astype(str) + "_" + F["RURAL"].astype(int).astype(str)
    tr, tmp = train_test_split(F.index, test_size=0.4, stratify=strat, random_state=SPLIT_SEED)
    va, te = train_test_split(tmp, test_size=0.5, stratify=strat[tmp], random_state=SPLIT_SEED)
    F["SPLIT"] = "train"; F.loc[va, "SPLIT"] = "validation"; F.loc[te, "SPLIT"] = "test"
F.to_parquet(os.path.join(a.data, "features.parquet"), index=False)
print(F.groupby("SPLIT")[["OUTCOME", "RURAL"]].mean().round(3).to_string())
