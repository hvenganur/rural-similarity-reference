# Evidence-grounded patient similarity with uncertainty routing for rural chronic disease care

Reference implementation for the article *"Evidence-Grounded Patient-Similarity Risk Estimation with Uncertainty
Routing for Rural Chronic Disease Care: A Reproducible Study on Synthetic Texas Records"* (H. Venganur).

The system retrieves the 100 most similar past patients in a feature space weighted by outcome relevance, reports
"x of 100 similar past patients had the outcome" with a Wilson 95% interval, and routes patients for whom the
similarity estimate and a reference logistic model disagree (|p_kNN - p_LR| >= 0.125) to priority clinician review.

**All data are synthetic (Synthea). No real patient data are used or included.**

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
