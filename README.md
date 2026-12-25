# Explainable clinical risk prioritization using patient-similarity evidence (synthetic rural Texas records)

> **Version 2 (current).** Reference implementation for the article *"Explainable Clinical Risk Prioritization Using
> Patient-Similarity Evidence: A Reproducible Study on Synthetic Rural Healthcare Records"* (H. Venganur).
> Logistic regression ranks patients for limited review capacity; risk-aligned patient similarity (k = 200 nearest
> reference patients in a feature space weighted by |logistic coefficient|) supplies case-based evidence,
> "x of 200 similar past patients had the outcome" with a Wilson 95% interval and relevance measures.
> The version 1 material (random split, uncertainty routing) is kept below for transparency.

**All data are synthetic (Synthea). No real patient data are used or included.**

## Version 2: exact data
The exact analyzed datasets (development population 15,660 patients; independently generated external population
15,790 patients) are archived at **doi:10.5281/zenodo.25642277** with SHA-256 checksums and row counts.
Synthea runs can differ slightly between executions (fewer than 0.01% of rows in some tables), so use the archived
files, not the seeds alone, to reproduce the reported numbers. See `REGENERATION.md`.

## Version 2: reproduce
```
cd scripts
python unpack_dataset.py --zips <folder with the Zenodo files> --dest ../work      # verifies checksums
python s07_v2.py --mode develop --data ../work/development --rucc ../data/Ruralurbancontinuumcodes2023.csv \
                 --out ../work/v2                                                      # validation only; locks settings
python s07_v2.py --mode test --data ../work/external --ref-data ../work/development \
                 --rucc ../data/Ruralurbancontinuumcodes2023.csv --config ../data/locked_config_v2.json \
                 --out ../work/v2_external                                             # external test
python s08_evidence_quality.py --mode test --data ../work/external --ref-data ../work/development \
                 --rucc ../data/Ruralurbancontinuumcodes2023.csv --config ../data/locked_config_v2.json \
                 --out ../work/v2_external                                             # evidence quality by quintile
cd ../paper
python make_results_final.py      # builds results_final.json from ../results/v2_external (numbers in the article)
python make_figs_v2.py results_final.json
```
Design: reference patients indexed in 2023 and validation patients in 2024 (patient-disjoint, group seed 2028);
settings locked in `data/locked_config_v2.json` (k = 200, recalibration intercept 0.071 and slope 0.900,
secondary disagreement threshold 0.1026) before the external test on all 2,831 eligible 2025 patients of the
external population. To regenerate the populations instead: `s01_generate_main.py --seed-base 5026` and
`s03_generate_rural.py --seed-base 6000` for the external population (development: defaults 2026 and 3000),
each followed by `s02_combine.py`.

| Version 2 file | Purpose |
|---|---|
| `scripts/cohort.py` | cohort and features for a given index year |
| `scripts/s07_v2.py` | chronological development and external test |
| `scripts/s08_evidence_quality.py` | evidence relevance by risk quintile, caution rule, calibration quintiles |
| `scripts/unpack_dataset.py` | unpack and checksum-verify the archived dataset |
| `data/locked_config_v2.json` | locked version 2 settings |
| `results/v2_external/` | external-test outputs used in the article |
| `paper/` | scripts that turn the outputs into the article's numbers and figures |
| `REGENERATION.md` | regeneration of the external rural records and results of all three runs |

---

# Version 1 (superseded)


Reference implementation for the article *"Evidence-Grounded Patient-Similarity Risk Estimation with Uncertainty
Routing for Rural Chronic Disease Care: A Reproducible Study on Synthetic Texas Records"* (H. Venganur).

The system retrieves the 100 most similar past patients in a feature space weighted by outcome relevance, reports
"x of 100 similar past patients had the outcome" with a Wilson 95% interval, and routes patients for whom the
similarity estimate and a reference logistic model disagree (|p_kNN - p_LR| >= 0.125) to priority clinician review.

## Requirements
- Java 17+ and the Synthea build used in the study: commit `42693e9`, built 2026-12-18
  (`synthea-with-dependencies.jar`, SHA-256 `02c8d449dc1c0880ce9982f483952b50b544413d3dc0352da50dc1821839ec31`).
  Synthea's `master-branch-latest` release changes over time; exact reproduction needs this build.
- Python 3.10+: `pip install -r requirements.txt`
- USDA ERS 2023 Rural-Urban Continuum Codes, CSV (included as `data/Ruralurbancontinuumcodes2023.csv`;
  source: https://www.ers.usda.gov/data-products/rural-urban-continuum-codes).

## Reproduce
```
cd scripts
python s01_generate_main.py  --data ../work --jar synthea.jar          # 4 x 2,500 Texas patients, seeds 2027-2030
python s02_combine.py        --data ../work --part main                # CSV batches -> parquet
python s03_generate_rural.py --data ../work --rucc ../data/Ruralurbancontinuumcodes2023.csv --jar synthea.jar
python s02_combine.py        --data ../work --part rural               # 60 rural towns, seeds 3001-3060
python s04_cohort_features.py --data ../work --rucc ../data/Ruralurbancontinuumcodes2023.csv \
                              --split-file ../data/split_assignment.csv
python s05_develop.py        --data ../work                            # validation only; writes locked_config.json
python s06_test.py           --data ../work --config ../data/locked_config.json   # single test-set run
```
`data/split_assignment.csv` and `data/locked_config.json` are the split and configuration used in the article.
Without `--split-file`, a new stratified split is drawn (seed 2027). Generation takes about 1-2 hours on a
2-core machine; analysis takes minutes.

## Design summary
- Cohort: adults with diabetes, hypertension, heart failure, chronic kidney disease, or COPD diagnosed before index;
  index = first ambulatory/wellness/outpatient visit in 2025.
- Outcome: emergency or inpatient encounter, or death, within 365 days after index.
- Features (known at index only): age, sex, 10 condition flags, number of disorders, prior-year emergency/inpatient/
  clinic encounters, latest 8 labs and vitals with missingness flags, active medications, insulin.
- Race, ethnicity, insurance, and rurality are **not** model inputs; they are used only for the subgroup audit.
- Rurality: county name first, county code as fallback (Synthea county codes are sometimes inconsistent);
  RUCC 4-9 = rural.

## Files
| File | Purpose |
|---|---|
| `scripts/common.py` | settings, rurality mapping, Wilson interval |
| `scripts/s01..s06` | pipeline steps |
| `scripts/paper_figures.py` | figures in the article, drawn from the reported test results |

## License
MIT (code). Synthea is licensed separately (Apache 2.0). USDA data are U.S. Government works.

## Citation
See `CITATION.cff`.
