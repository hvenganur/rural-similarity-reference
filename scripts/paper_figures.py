import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
OUT = "figs/"

# Fig 1 workflow
fig, ax = plt.subplots(figsize=(3.45, 3.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
def box(x, y, w, h, t, fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc=fc, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.8)
def arr(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.8))
box(0.3, 8.5, 9.4, 1.1, "Index visit: features known at the visit\n(age, sex, diagnoses, prior use, latest labs, medications)")
box(0.3, 6.5, 4.4, 1.3, "Risk-aligned similarity\n(features weighted\nby |coefficient|)", "#e8e8e8")
box(5.3, 6.5, 4.4, 1.3, "Reference model\n(logistic regression)")
box(0.3, 4.4, 4.4, 1.4, "Evidence: 100 most\nsimilar past patients,\nx of 100 had outcome,\nWilson 95% CI", "#e8e8e8")
box(5.3, 4.4, 4.4, 1.4, "Uncertainty check:\n|p_kNN - p_LR| >= 0.125 ?", "#e8e8e8")
box(0.3, 2.0, 2.9, 1.6, "Lower or higher\nrisk + evidence\nsummary")
box(3.55, 2.0, 2.9, 1.6, "Uncertain:\npriority clinician\nreview", "#d0d0d0")
box(6.8, 2.0, 2.9, 1.6, "Review list at\nfixed capacity\n(10-30%)")
box(0.3, 0.1, 9.4, 1.1, "Subgroup audit (not model inputs): rurality, sex, race,\nethnicity, insurance")
arr(2.5, 8.5, 2.5, 7.85); arr(7.5, 8.5, 7.5, 7.85); arr(2.5, 6.5, 2.5, 5.85); arr(7.5, 6.5, 7.5, 5.85)
arr(4.7, 5.1, 5.3, 5.1); arr(1.75, 4.4, 1.75, 3.65); arr(7.5, 4.4, 5.0, 3.65); arr(6.45, 2.8, 6.8, 2.8)
fig.tight_layout(pad=0.1); fig.savefig(OUT + "fig1_workflow.png", dpi=300); plt.close(fig)

# Fig 2 capture
import numpy as np
W = ["10%", "20%", "30%"]
data = {"Logistic regression": ([25.8, 42.7, 55.6], [20.2, 33.8, 48.3], [31.9, 48.7, 63.3]),
        "Risk-aligned kNN": ([21.8, 35.5, 53.2], [16.5, 28.9, 45.8], [27.9, 42.9, 61.7]),
        "kNN + uncertain-first": ([25.0, 37.1, 54.8], [19.0, 30.5, 47.3], [30.5, 44.5, 62.6])}
fig, ax = plt.subplots(figsize=(3.45, 2.2)); x = np.arange(3); wd = 0.26
for j, (name, (m, lo, hi)) in enumerate(data.items()):
    m, lo, hi = map(np.array, (m, lo, hi))
    ax.bar(x + (j - 1) * wd, m, wd, label=name, color=["#555555", "#aaaaaa", "#dddddd"][j], edgecolor="black", lw=0.5,
           yerr=[m - lo, hi - m], capsize=2, error_kw=dict(lw=0.6))
ax.set_xticks(x); ax.set_xticklabels(W); ax.set_xlabel("Share of patients reviewed"); ax.set_ylabel("Outcomes caught (%)")
ax.set_ylim(0, 70); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout(pad=0.2); fig.savefig(OUT + "fig2_capture.png", dpi=300); plt.close(fig)

# Fig 3 calibration
pred = [0.071, 0.116, 0.154, 0.211, 0.318]; obs = [0.061, 0.159, 0.165, 0.321, 0.379]; n = [132, 107, 115, 112, 116]
se = [1.96 * np.sqrt(o * (1 - o) / k) for o, k in zip(obs, n)]
fig, ax = plt.subplots(figsize=(3.0, 2.4))
ax.plot([0, 0.5], [0, 0.5], ls="--", c="gray", lw=0.8, label="Perfect calibration")
ax.errorbar(pred, obs, yerr=se, fmt="o", c="black", ms=3.5, capsize=2, lw=0.8, label="Risk-aligned kNN (quintiles)")
ax.set_xlabel("Mean predicted risk"); ax.set_ylabel("Observed outcome rate"); ax.set_xlim(0, 0.5); ax.set_ylim(0, 0.5)
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout(pad=0.2); fig.savefig(OUT + "fig3_calibration.png", dpi=300); plt.close(fig)

# Fig 4 fairness
rows = [("Rural (n=204)", .732, .754), ("Urban (n=378)", .692, .714), ("Female (n=285)", .680, .710), ("Male (n=297)", .734, .736),
        ("Black (n=74)", .599, .640), ("White (n=487)", .721, .736), ("Hispanic (n=225)", .649, .692), ("Non-Hispanic (n=357)", .745, .755),
        ("Low-access ins. (n=41)", .705, .773), ("Medicare (n=282)", .730, .741), ("Private (n=259)", .653, .686)]
fig, ax = plt.subplots(figsize=(3.45, 2.9)); y = np.arange(len(rows))[::-1]
ax.scatter([r[1] for r in rows], y, marker="o", c="black", s=14, label="Risk-aligned kNN", zorder=3)
ax.scatter([r[2] for r in rows], y, marker="^", facecolors="white", edgecolors="black", s=16, label="Logistic regression", zorder=3)
for yy, r in zip(y, rows):
    ax.plot([r[1], r[2]], [yy, yy], c="gray", lw=0.6)
ax.axvline(0.708, ls=":", c="gray", lw=0.8)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=6.5); ax.set_xlabel("AUROC (test set)"); ax.set_xlim(0.55, 0.8)
ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
fig.tight_layout(pad=0.2); fig.savefig(OUT + "fig4_fairness.png", dpi=300); plt.close(fig)
print("ok")
