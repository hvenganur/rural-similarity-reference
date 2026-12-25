"""Unpack the archived Zenodo dataset (doi:10.5281/zenodo.25642277) into the folder layout the scripts expect:
DEST/development/parquet/{main,rural} and DEST/external/parquet/{main,rural}. Verifies SHA-256 checksums."""
import argparse, hashlib, os, zipfile
ap = argparse.ArgumentParser()
ap.add_argument("--zips", required=True, help="folder with the downloaded Zenodo files")
ap.add_argument("--dest", required=True)
a = ap.parse_args()
sums = dict(l.split()[::-1] for l in open(os.path.join(a.zips, "SHA256SUMS.txt")) if l.strip())
bad = 0
for z, pop, part in [("development_main", "development", "main"), ("development_rural", "development", "rural"),
                     ("external_main", "external", "main"), ("external_rural", "external", "rural")]:
    zp = os.path.join(a.zips, z + ".zip")
    ok = hashlib.sha256(open(zp, "rb").read()).hexdigest() == sums[z + ".zip"]
    bad += not ok
    out = os.path.join(a.dest, pop, "parquet", part); os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(zp) as f:
        for m in f.namelist():
            open(os.path.join(out, os.path.basename(m)), "wb").write(f.read(m))
    print(f"{z}.zip checksum {'OK' if ok else 'MISMATCH'} -> {out}")
print("all checksums OK" if not bad else f"{bad} checksum mismatch(es)")
