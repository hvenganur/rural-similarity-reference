"""Combine Synthea CSV batches into one parquet file per table (all columns as strings)."""
import argparse, glob, os
import pyarrow as pa, pyarrow.csv as pv, pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--part", choices=["main", "rural"], required=True)
a = ap.parse_args()
dirs = sorted(glob.glob(os.path.join(a.data, "raw", a.part, "*", "csv")))
out = os.path.join(a.data, "parquet", a.part)
os.makedirs(out, exist_ok=True)
for fn in sorted(os.listdir(dirs[0])):
    if not fn.endswith(".csv"):
        continue
    w, n = None, 0
    for d in dirs:
        src = os.path.join(d, fn)
        if not os.path.exists(src):
            continue
        cols = open(src).readline().strip().split(",")
        rd = pv.open_csv(src, read_options=pv.ReadOptions(block_size=64 << 20),
                         convert_options=pv.ConvertOptions(column_types={c: pa.string() for c in cols}))
        for b in rd:
            if w is None:
                w = pq.ParquetWriter(os.path.join(out, fn[:-4] + ".parquet"), b.schema, compression="zstd")
            w.write_batch(b.cast(w.schema) if b.schema != w.schema else b)
            n += b.num_rows
    if w:
        w.close()
    print(f"{a.part}/{fn[:-4]}: {n:,} rows from {len(dirs)} folders")
