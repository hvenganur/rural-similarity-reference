"""Figures for version 2, drawn from the results file (results_v2.json or the transcribed console output)."""
import json, sys, os
os.makedirs("figs", exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results_from_output.json"))
fl = R["flow"]

# Fig 1: architecture and study design with counts
fig, ax = plt.subplots(figsize=(3.45, 4.1)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 12.4)
def box(x, y, w, h, t, fc="#ffffff", fs=5.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07", fc=fc, ec="black", lw=0.7))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.7))
box(0.1, 11.0, 4.7, 1.25, f"Development population\n{fl['development_population']:,} synthetic patients\n({fl['dev_rural']:,} rural)")
box(5.2, 11.0, 4.7, 1.25, f"External population\n{fl['external_population']:,} synthetic patients\n({fl['external_rural_population']:,} rural), new seeds")
box(0.1, 8.9, 4.7, 1.6, f"Patient-disjoint groups\nReference: 2023 visits\nn={fl['reference_2023']:,}\nValidation: 2024 visits\nn={fl['validation_2024']:,}", "#eeeeee")
box(5.2, 8.9, 4.7, 1.6, f"External test\nall eligible, index 2025\nn={fl['external_eligible_2025']:,}", "#eeeeee")
arr(2.45, 11.0, 2.45, 10.55); arr(7.55, 11.0, 7.55, 10.55)
box(0.1, 6.6, 4.7, 1.8, "Locked on validation:\nk = 200, recalibration,\nreview levels 10-30%")
arr(2.45, 8.9, 2.45, 8.45)
box(0.1, 4.2, 4.7, 1.9, "Logistic regression\n(trained on reference)\n-> risk ranking", "#dddddd")
box(5.2, 4.2, 4.7, 1.9, "Risk-aligned similarity\n(|coefficient| weights)\n-> 200 comparable patients", "#dddddd")
arr(2.45, 6.6, 2.45, 6.15); arr(4.8, 7.5, 6.2, 6.15); arr(7.55, 8.9, 7.55, 6.15); arr(6.0, 8.9, 4.3, 6.15)
box(0.1, 1.7, 9.8, 2.0, "Review list ranked by logistic risk; each patient shown with\n\"x of 200 similar past patients had the outcome (95% CI)\"\nplus evidence relevance (shared conditions, age gap,\nprior-ER match)")
arr(2.45, 4.2, 2.45, 3.75); arr(7.55, 4.2, 7.55, 3.75)
box(0.1, 0.05, 9.8, 1.15, "Clinician review. Subgroup audit by rurality, sex, race,\nethnicity, insurance (not model inputs)")
arr(5, 1.7, 5, 1.25)
fig.tight_layout(pad=0.1); fig.savefig("figs/fig1_design.png", dpi=300); plt.close(fig)

# Fig 2: outcomes caught at review capacity
fig, ax = plt.subplots(figsize=(3.45, 2.2)); x = np.arange(3); wd = 0.26
names = ["LR ranking", "kNN ranking", "uncertain-first"]; labels = ["Logistic regression (primary)", "Similarity estimate", "Uncertain-first"]
for j, nm in enumerate(names):
    v = np.array([R["review"][W][nm] for W in ["0.1", "0.2", "0.3"]])
    ax.bar(x + (j - 1) * wd, v[:, 0], wd, label=labels[j], color=["#555555", "#aaaaaa", "#dddddd"][j], edgecolor="black", lw=0.5,
           yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=2, error_kw=dict(lw=0.6))
ax.set_xticks(x); ax.set_xticklabels(["10%", "20%", "30%"]); ax.set_xlabel("Share of patients reviewed")
ax.set_ylabel("Outcomes caught (%)"); ax.set_ylim(0, 65); ax.legend(fontsize=6.3, frameon=False, loc="upper left")
fig.tight_layout(pad=0.2); fig.savefig("figs/fig2_review.png", dpi=300); plt.close(fig)

# Fig 3: subgroup AUROC with CIs
rows = R["fairness"]
fig, ax = plt.subplots(figsize=(3.45, 3.1)); yy = np.arange(len(rows))[::-1]
ax.errorbar([r[3] for r in rows], yy + 0.15, xerr=[[r[3] - r[4] for r in rows], [r[5] - r[3] for r in rows]], fmt="^", ms=3.5,
            mfc="white", mec="black", ecolor="gray", lw=0.7, capsize=1.5, label="Logistic regression")
ax.errorbar([r[6] for r in rows], yy - 0.15, xerr=[[r[6] - r[7] for r in rows], [r[8] - r[6] for r in rows]], fmt="o", ms=3,
            c="black", ecolor="black", lw=0.7, capsize=1.5, label="Similarity estimate")
ax.axvline(R["discrimination"]["Logistic regression"]["AUROC"][0], ls=":", c="gray", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([f"{r[0]} (n={r[1]:,})" for r in rows], fontsize=6.2)
ax.set_xlabel("AUROC, external test (95% CI)"); ax.set_xlim(0.45, 0.82)
ax.legend(fontsize=6.3, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
fig.tight_layout(pad=0.2); fig.savefig("figs/fig3_subgroups.png", dpi=300); plt.close(fig)
print("figures written")

# Fig 4: calibration by quintile
fig, ax = plt.subplots(figsize=(3.0, 2.5))
ax.plot([0, 0.55], [0, 0.55], ls="--", c="gray", lw=0.8, label="Perfect calibration")
for nm, mk, fc in [("Logistic regression", "^", "white"), ("kNN recalibrated", "o", "black")]:
    qq = np.array(R["cal_quintiles"][nm])
    se = 1.96 * np.sqrt(qq[:, 2] * (1 - qq[:, 2]) / qq[:, 0])
    ax.errorbar(qq[:, 1], qq[:, 2], yerr=se, fmt=mk, ms=4, mfc=fc, mec="black", ecolor="black", lw=0.7, capsize=2,
                label=nm.replace("kNN recalibrated", "Similarity (recalibrated)"))
ax.set_xlabel("Mean predicted risk (quintile)"); ax.set_ylabel("Observed outcome rate"); ax.set_xlim(0, 0.55); ax.set_ylim(0, 0.55)
ax.legend(fontsize=6.3, frameon=False, loc="upper left")
fig.tight_layout(pad=0.2); fig.savefig("figs/fig4_calibration.png", dpi=300); plt.close(fig)

# Fig 5: evidence quality by logistic-risk quintile
qn = R["quintiles"]
fig, ax1 = plt.subplots(figsize=(3.45, 2.75)); x = np.arange(1, 6)
ax1.plot(x, [q[5] * 100 for q in qn], "o-", c="black", ms=3.5, lw=0.9, label="Same condition profile (%)")
ax1.plot(x, [q[7] * 100 for q in qn], "s--", c="black", ms=3.5, lw=0.9, mfc="white", label="Same prior-ER status (%)")
ax1.plot(x, [q[8] * 100 for q in qn], "^:", c="gray", ms=3.5, lw=0.9, label="Caution rule triggered (%)")
ax1.set_ylim(0, 105); ax1.set_ylabel("Percent"); ax1.set_xticks(x); ax1.set_xticklabels(["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"])
ax1.set_xlabel("Quintile of logistic risk")
ax2 = ax1.twinx(); ax2.bar(x, [q[6] for q in qn], 0.35, color="#dddddd", edgecolor="black", lw=0.4, zorder=0, label="Median age gap (years)")
ax2.set_ylim(0, 40); ax2.set_ylabel("Median age gap (years)")
ax1.set_zorder(ax2.get_zorder() + 1); ax1.patch.set_visible(False)
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=5.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout(pad=0.2); fig.savefig("figs/fig5_evidence_quintiles.png", dpi=300); plt.close(fig)
print("figures 4-5 written")
