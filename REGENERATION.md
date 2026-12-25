# Regeneration of the external rural records (version 2)

**What happened.** After the version 2 external test (24 Dec 2026), two tables of the external rural population
(`encounters`, `observations`) were lost from cloud storage during a storage-space cleanup. The other external
tables and the entire development population were unaffected.

**What was done.** The external rural population was regenerated with `s03_generate_rural.py --seed-base 6000`
(seeds 6001-6060) and the same Synthea jar (SHA-256 `02c8d449dc1c0880ce9982f483952b50b544413d3dc0352da50dc1821839ec31`),
then combined with `s02_combine.py`. The locked configuration (`locked_config_v2.json`: k = 200, recalibration
intercept 0.071 and slope 0.900, threshold 0.1026) was never changed.

**Verification.** In each of two independent regenerations, the 4,686 rural patients had identical patient identifiers
and the encounter table had the same row count (291,268). Record contents were compared by row counts, not field by field. Other tables differ slightly between Synthea runs
(for example observations: 3,792,181 versus 3,792,149 rows; conditions: 174,278 versus 174,277), i.e., fewer than
0.01% of records. Seeds alone therefore do not guarantee exact replication; the exact analyzed datasets are archived
with checksums (see the paper's Data and Code Availability statement).

**Results of all three runs (external test, 2,831 patients, 611 outcomes in each).**

| Run | Data | LR AUROC | Similarity AUROC | Flagged |
|---|---|---|---|---|
| 1 | original data (24 Dec) | 0.675 | 0.675 | 373 |
| 2 | original tables + regenerated encounters/observations (mixed) | 0.675 | 0.675 | 376 |
| 3 | all rural tables from one regeneration (reported) | 0.674 | 0.675 | 374 |

**Why run 3 is reported.** It is the only copy in which all rural tables come from a single generation run and that can
be archived in full. It was chosen for consistency before its results were seen, not on the basis of its results.
