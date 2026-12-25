"""Run from the paper/ folder. Build the manuscript results file directly from the external-test outputs (results_v2.json,
evidence_quintiles.json, fairness_v2.csv). Development-only values (validation AUROCs, development flow)
come from the development run and are carried over from results_from_output.json."""
import json, csv
old = json.load(open("results_from_output.json"))
R = json.load(open("../results/v2_external/results_v2.json"))
Q = json.load(open("../results/v2_external/evidence_quintiles.json"))
L = json.load(open("../data/locked_config_v2.json"))
assert L["k_neighbors"] == R["config"]["k_neighbors"] == Q["k"] == 200
assert L["recalibration"] == R["config"]["recalibration"] == Q["recalibration"]
assert L["uncertainty_threshold_secondary"] == R["config"]["uncertainty_threshold_secondary"] == Q["tau"]
out = {"note": "built by make_results_final.py from the final external-test output files (25 Dec 2026)"}
fl = dict(old["flow"]); fl.update({k: v for k, v in R["flow"].items() if k not in ("outcome_rate", "rural_share")})
fl["outcome_rate"] = dict(old["flow"]["outcome_rate"], **R["flow"]["outcome_rate"])
fl["rural_share"] = dict(old["flow"]["rural_share"], **R["flow"]["rural_share"])
out["flow"] = fl
out["validation"] = old["validation"]
out["n"], out["events"] = R["n"], R["events"]
out["discrimination"] = R["discrimination"]
out["auroc_diff_knn_minus_lr"] = R["auroc_diff_knn_minus_lr"]
out["calibration"] = {k: [v["mean_pred"], v["observed"], v["slope"], v["intercept"]] for k, v in R["calibration"].items()}
rv = {}
for key, val in R["review"].items():
    name, lvl = key.split("@"); name = name.replace(" (primary)", "")
    rv.setdefault(lvl, {})[name] = [100 * x for x in val]
out["review"] = rv
f = R["flag_secondary"]
out["flag"] = {"n": f["n_flagged"], "rate": f["rate"], "outcome_flagged": f["outcome_flagged"],
               "outcome_unflagged": f["outcome_unflagged"], "knn_lower": f["knn_lower_than_lr"],
               "or": f["adjusted_or_ci_p"][:3], "p": f["adjusted_or_ci_p"][3]}
e = R["evidence"]
out["evidence"] = {"profile": e["same_major_condition_profile"], "age_diff": e["median_abs_age_diff_years"],
                   "same_er": e["same_prior_er_status"], "rural_share": e["rural_share_neighbors_of_rural"],
                   "jaccard": e["stability_jaccard_median"], "sd": e["stability_estimate_sd_median"],
                   "spearman": e["spearman_knn_lr"], "top20_overlap": e["top20_overlap_knn_lr"]}
names = {("RURAL_G", "rural"): "Rural", ("RURAL_G", "urban"): "Urban", ("GENDER", "F"): "Female", ("GENDER", "M"): "Male",
         ("RACE_G", "black"): "Black", ("RACE_G", "other"): "Other race", ("RACE_G", "white"): "White",
         ("ETHNICITY", "hispanic"): "Hispanic", ("ETHNICITY", "nonhispanic"): "Non-Hispanic",
         ("INS_GROUP", "Low-access"): "Low-access ins.", ("INS_GROUP", "Medicare"): "Medicare", ("INS_GROUP", "Private"): "Private"}
rows = list(csv.DictReader(open("../results/v2_external/fairness_v2.csv")))
out["fairness"] = [[names[(r["group"], r["value"])], int(r["n"]), int(r["events"])] +
                   [float(r[c]) for c in ["AUROC_LR", "LR_lo", "LR_hi", "AUROC_kNN", "kNN_lo", "kNN_hi", "caught20_LR",
                                          "mean_pred_recal", "obs_rate"]] for r in rows]
a = R["ablation_oversampling"]
out["ablation"] = {k: [a[k]["pool"], a[k]["rural_auroc"], a[k]["urban_auroc"], a[k]["rural_share_neighbors_of_rural"]] for k in a}
out["tau"] = Q["tau"]
out["quintiles"] = [[x["q"].split()[0], x["n"], x["mean_lr"], x["mean_knn"], x["observed"], x["profile_median"],
                     x["age_gap_median"], x["same_er_median"], x["caution_share"]] for x in Q["quintiles"]]
out["caution"] = Q["caution"]
out["cal_quintiles"] = Q["calibration_quintiles"]
out["examples"] = R["examples"]
json.dump(out, open("results_final.json", "w"), indent=1)
print("ok", [r[0] for r in out["fairness"]])
