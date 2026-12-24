"""Shared settings and helpers for the rural patient-similarity study."""
import os
import numpy as np
import pandas as pd

REF_DATE = "20261231"
EXCLUDED = "claims.csv,claims_transactions.csv,imaging_studies.csv,devices.csv,supplies.csv"
CHRONIC_RX = r"(?<!pre)diabetes|hypertension|heart failure|chronic kidney|chronic obstructive"
CHR = {
    "DIABETES": r"(?<!pre)diabetes", "PREDIABETES": r"prediabetes",
    "HYPERTENSION": r"hypertension", "HEART_FAILURE": r"heart failure",
    "CAD": r"ischemic heart|coronary|myocardial infarction",
    "CKD": r"chronic kidney", "COPD": r"chronic obstructive|emphysema|chronic bronchitis",
    "ASTHMA": r"asthma", "OBESITY": r"obesity|body mass index 30",
    "HYPERLIPIDEMIA": r"hyperlipidemia|hypertriglyceridemia",
}
LABS = {"HBA1C": ["4548-4"], "SBP": ["8480-6"], "DBP": ["8462-4"], "BMI": ["39156-5"],
        "EGFR": ["33914-3", "98979-8", "62238-1"], "LDL": ["18262-6", "2089-1"],
        "CREATININE": ["2160-0", "38483-4"], "GLUCOSE": ["2339-0", "2345-7"]}
LABCOLS = list(LABS)
X_COLS = (["AGE", "MALE"] + list(CHR) + ["N_DISORDERS", "PRIOR_ER", "PRIOR_INPATIENT", "PRIOR_CLINIC",
          "N_ACTIVE_MEDS", "INSULIN"] + LABCOLS + [c + "_MISSING" for c in LABCOLS])
SPLIT_SEED = 2027
K = 100


def load(data, name, cols=None, filters=None):
    """Concatenate a table from the main and rural parquet folders."""
    parts = []
    for sub in ["main", "rural"]:
        f = os.path.join(data, "parquet", sub, f"{name}.parquet")
        if os.path.exists(f):
            parts.append(pd.read_parquet(f, columns=cols, filters=filters))
    return pd.concat(parts, ignore_index=True)


def rucc_maps(rucc_csv):
    """Texas county maps (FIPS -> RUCC, county name -> RUCC) from the USDA 2023 long-format CSV."""
    r = pd.read_csv(rucc_csv, encoding="latin-1", dtype=str)
    r = r[(r["Attribute"] == "RUCC_2023") & (r["FIPS"].str.zfill(5).str.startswith("48"))].copy()
    r["RUCC"] = pd.to_numeric(r["Value"])
    return dict(zip(r["FIPS"].str.zfill(5), r["RUCC"])), dict(zip(r["County_Name"].str.strip(), r["RUCC"]))


def classify_rurality(p, fips2rucc, name2rucc):
    """County name first (Synthea county codes are sometimes inconsistent), code as fallback. RUCC >= 4 = rural."""
    p = p.copy()
    p["FIPS5"] = p["FIPS"].apply(lambda x: f"{int(float(x)):05d}" if pd.notna(x) and str(x) != "" else None)
    by_name = p["COUNTY"].str.strip().map(name2rucc)
    by_code = p["FIPS5"].map(fips2rucc)
    p["RUCC_2023"] = by_name.fillna(by_code)
    p["MATCH"] = np.where(by_name.notna(), "by name", np.where(by_code.notna(), "by code", "none"))
    p["RURAL"] = p["RUCC_2023"].ge(4).where(p["RUCC_2023"].notna())
    return p


def wilson(x, n, z=1.96):
    n = np.maximum(n, 1)
    ph = x / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h
