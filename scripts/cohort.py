"""Cohort and feature construction for a given index year (reusable)."""
import os
import numpy as np, pandas as pd
from common import load, rucc_maps, classify_rurality, CHRONIC_RX, CHR, LABS, LABCOLS


def patient_index(data, rucc):
    f2r, n2r = rucc_maps(rucc)
    pp = []
    for sub, label in [("main", "main"), ("rural", "rural_oversample")]:
        f = os.path.join(data, "parquet", sub, "patients.parquet")
        if os.path.exists(f):
            x = classify_rurality(pd.read_parquet(f), f2r, n2r); x["SOURCE"] = label; pp.append(x)
    return pd.concat(pp, ignore_index=True)


def build(data, pi, year, tables=None):
    """Eligible adults with a major chronic disease; index = first clinic visit in `year`; 12-month outcome."""
    if tables is None:
        tables = {}
    pat = pi[["Id", "BIRTHDATE", "DEATHDATE", "GENDER", "RACE", "ETHNICITY"]].copy()
    pat["BIRTHDATE"] = pd.to_datetime(pat["BIRTHDATE"], utc=True)
    pat["DEATHDATE"] = pd.to_datetime(pat["DEATHDATE"], utc=True, errors="coerce")
    if "enc" not in tables:
        tables["enc"] = load(data, "encounters", ["Id", "PATIENT", "START", "ENCOUNTERCLASS", "PAYER"])
        tables["enc"]["START"] = pd.to_datetime(tables["enc"]["START"], utc=True)
        tables["con"] = load(data, "conditions", ["PATIENT", "START", "DESCRIPTION"])
        tables["con"]["START"] = pd.to_datetime(tables["con"]["START"], utc=True)
    enc, con = tables["enc"], tables["con"]
    D365 = pd.Timedelta(days=365)

    first_dx = con[con["DESCRIPTION"].str.lower().str.contains(CHRONIC_RX, regex=True)].groupby("PATIENT")["START"].min().rename("FIRST_DX")
    Y0, Y1 = pd.Timestamp(f"{year}-01-01", tz="UTC"), pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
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
    print(f"cohort {year}:", len(coh), "| outcome rate:", round(coh["OUTCOME"].mean(), 3))

    F = coh.copy()
    if "pay" not in tables:
        tables["pay"] = load(data, "payers", ["Id", "NAME"])
    pay = tables["pay"].drop_duplicates("Id").rename(columns={"Id": "PAYER", "NAME": "PAYER_NAME"})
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
    if "obs" not in tables:
        tables["obs"] = load(data, "observations", ["DATE", "PATIENT", "CODE", "VALUE"], filters=[("CODE", "in", [c for v in LABS.values() for c in v])])
        tables["obs"]["DATE"] = pd.to_datetime(tables["obs"]["DATE"], utc=True)
        tables["obs"]["VALUE"] = pd.to_numeric(tables["obs"]["VALUE"], errors="coerce")
    obs = tables["obs"]
    obs = obs[obs["PATIENT"].isin(F["PATIENT"])].copy()
    obs["NAME"] = obs["CODE"].map(code2name)
    obs = obs.merge(F[["PATIENT", "INDEX_DATE"]], on="PATIENT")
    obs = obs[(obs["DATE"] <= obs["INDEX_DATE"]) & (obs["DATE"] >= obs["INDEX_DATE"] - 3 * D365)]
    last = obs.sort_values("DATE").groupby(["PATIENT", "NAME"])["VALUE"].last().unstack()
    for c in LABCOLS:
        if c not in last.columns:
            last[c] = np.nan
    F = F.merge(last[LABCOLS], left_on="PATIENT", right_index=True, how="left")

    if "med" not in tables:
        tables["med"] = load(data, "medications", ["PATIENT", "START", "STOP", "DESCRIPTION"])
        tables["med"]["START"] = pd.to_datetime(tables["med"]["START"], utc=True)
        tables["med"]["STOP"] = pd.to_datetime(tables["med"]["STOP"], utc=True, errors="coerce")
    med = tables["med"][tables["med"]["PATIENT"].isin(F["PATIENT"])].copy()
    med = med.merge(F[["PATIENT", "INDEX_DATE"]], on="PATIENT")
    act = med[(med["START"] <= med["INDEX_DATE"]) & (med["STOP"].isna() | (med["STOP"] > med["INDEX_DATE"]))]
    F["N_ACTIVE_MEDS"] = F["PATIENT"].map(act.groupby("PATIENT")["DESCRIPTION"].nunique()).fillna(0).astype(int)
    F["INSULIN"] = F["PATIENT"].isin(act.loc[act["DESCRIPTION"].str.lower().str.contains("insulin"), "PATIENT"]).astype(int)
    F["MALE"] = (F["GENDER"] == "M").astype(int)
    for c in LABCOLS:
        F[c + "_MISSING"] = F[c].isna().astype(int)


    F["INDEX_YEAR"] = year
    return F
