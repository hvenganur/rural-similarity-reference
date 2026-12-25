"""Generate the main synthetic Texas population with Synthea (4 batches x 2,500 by default)."""
import argparse, os, subprocess
from common import REF_DATE, EXCLUDED

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--jar", default="synthea.jar")
ap.add_argument("--batches", type=int, default=4)
ap.add_argument("--per-batch", type=int, default=2500)
ap.add_argument("--seed-base", type=int, default=2026, help="batch i uses seed seed_base + i (2026 = development cohort)")
a = ap.parse_args()
os.makedirs(a.data, exist_ok=True)
log = open(os.path.join(a.data, "generation_settings.txt"), "a")
for i in range(1, a.batches + 1):
    out = os.path.join(a.data, "raw", "main", f"batch_{i}")
    if os.path.exists(os.path.join(out, "csv", "patients.csv")):
        print(f"batch {i} exists, skipping"); continue
    os.makedirs(out, exist_ok=True)
    seed = str(a.seed_base + i)
    args = ["java", "-jar", a.jar, "-s", seed, "-cs", seed, "-r", REF_DATE, "-p", str(a.per_batch),
            f"--exporter.baseDirectory={out}/", "--exporter.csv.export=true", "--exporter.fhir.export=false",
            f"--exporter.csv.excluded_files={EXCLUDED}", "Texas"]
    log.write(" ".join(args) + "\n"); log.flush()
    with open(os.path.join(out, "log.txt"), "w") as lf:
        r = subprocess.run(args, stdout=lf, stderr=subprocess.STDOUT)
    print(f"batch {i}: exit {r.returncode}", flush=True)
