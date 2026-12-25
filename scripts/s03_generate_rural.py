"""Oversample rural Texas towns: the 60 most frequent rural towns in the main data, ~4,000 patients in proportion."""
import argparse, os, subprocess
import pandas as pd
from common import REF_DATE, EXCLUDED, rucc_maps, classify_rurality

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--rucc", required=True)
ap.add_argument("--jar", default="synthea.jar")
ap.add_argument("--towns", type=int, default=60)
ap.add_argument("--total", type=int, default=4000)
ap.add_argument("--seed-base", type=int, default=3000, help="town k uses seed seed_base + k (3000 = development cohort)")
a = ap.parse_args()
f2r, n2r = rucc_maps(a.rucc)
p = classify_rurality(pd.read_parquet(os.path.join(a.data, "parquet", "main", "patients.parquet")), f2r, n2r)
towns = p[p["RURAL"] == True]["CITY"].value_counts().head(a.towns)
alloc = (towns / towns.sum() * a.total).round().astype(int).clip(lower=20)
alloc.to_csv(os.path.join(a.data, "town_allocation.csv"))
log = open(os.path.join(a.data, "rural_generation_settings.txt"), "a")
for k, (town, n) in enumerate(alloc.items(), start=1):
    out = os.path.join(a.data, "raw", "rural", f"town_{k:02d}")
    if os.path.exists(os.path.join(out, "csv", "patients.csv")):
        continue
    os.makedirs(out, exist_ok=True)
    seed = str(a.seed_base + k)
    args = ["java", "-jar", a.jar, "-s", seed, "-cs", seed, "-r", REF_DATE, "-p", str(n),
            f"--exporter.baseDirectory={out}/", "--exporter.csv.export=true", "--exporter.fhir.export=false",
            f"--exporter.csv.excluded_files={EXCLUDED}", "Texas", town]
    log.write(" ".join(args) + "\n"); log.flush()
    with open(os.path.join(out, "log.txt"), "w") as lf:
        r = subprocess.run(args, stdout=lf, stderr=subprocess.STDOUT)
    print(f"{k:2d}. {town}: {n} patients, exit {r.returncode}", flush=True)
