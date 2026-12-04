"""Figures for the report and slides, made only from the result tables (no recomputation).

Run from the project folder:  pixi run make-figures   (Snakemake rule: make_figures)
Reads:  results/evaluation/{results,length_sensitivity}.tsv, results/tmalign/comparison.tsv
Writes: results/figures/
  fig1_feature_sets.png  AUPR of each feature set at class / fold / fold without homology
  fig2_long_range_K.png  AUPR of the ordered graphlet sets vs long-range K
  fig3_cutoff.png        AUPR vs Cα contact cutoff (sweep set: domains passing at every cutoff)
  fig4_length.png        length sensitivity: correlation with |Δ length|; length-matched pairs
  fig5_tmalign.png       graphlets vs TM-align on the same subset of pairs
All panels use the main PCA setting (first value of evaluation.pca_scale).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

cfg = yaml.safe_load(open("config/config.yaml"))
ev = cfg["evaluation"]
MAIN = float(cfg["network"]["cutoff"])
SCALE = str((ev["pca_scale"] if isinstance(ev["pca_scale"], list) else [ev["pca_scale"]])[0])
OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Feature sets in a fixed order; each keeps the same colour in every figure
SETS = ["Existing-all", "Graphlet-3-4", "NormGraphlet-3-4", "OrderedGraphlet-3-4",
        "NormOrderedGraphlet-3-4", "TM-align"]
LABEL = {"Existing-all": "Network\nstatistics", "Graphlet-3-4": "Graphlets",
         "NormGraphlet-3-4": "Norm.\ngraphlets", "OrderedGraphlet-3-4": "Ordered\ngraphlets",
         "NormOrderedGraphlet-3-4": "Norm.\nordered\ngraphlets", "TM-align": "TM-align"}
COLOR = dict(zip(SETS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
LEVELS = [("class", "CATH class"), ("fold", "CATH fold (topology)"),
          ("fold_nohomology", "Fold, no homology\n(different superfamily)")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def read_tsv(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  {OUT / name}")


def random_line(ax, y, label=True):
    ax.axhline(y, color=MUTED, linestyle="--", linewidth=1)
    if label:
        ax.annotate("random", (1, y), xycoords=("axes fraction", "data"), xytext=(2, 0),
                    textcoords="offset points", va="center", fontsize=8, color=MUTED)


def bar_panel(ax, values, random, title):
    """One bar per method, value printed above each bar, random baseline dashed."""
    names = [m for m in SETS if m in values]
    x = range(len(names))
    bars = ax.bar(x, [values[m][0] for m in names], color=[COLOR[m] for m in names],
                  width=0.75, edgecolor="white", linewidth=1.5)
    for b, m in zip(bars, names):
        k = values[m][1]
        ax.annotate(f"{b.get_height():.3f}" + (f"\nK={k}" if k else ""),
                    (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    random_line(ax, random)
    ax.set_xticks(list(x), [LABEL[m] for m in names], fontsize=7.5)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(values[m][0] for m in names) * 1.25)


rows = read_tsv("results/evaluation/results.tsv")
main = [r for r in rows if r["dataset"] == "main" and float(r["cutoff"]) == MAIN
        and r["pca_scale"] == SCALE]

# ---- Fig 1: feature sets (main set, best K for ordered sets)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (level, title) in zip(axes, LEVELS):
    lv = [r for r in main if r["level"] == level]
    vals = {}
    for name in SETS[:-1]:
        best = max((r for r in lv if r["feature_set"] == name), key=lambda r: float(r["aupr"]))
        vals[name] = (float(best["aupr"]), best["K"])
    bar_panel(ax, vals, float(lv[0]["random_aupr"]), title)
axes[0].set_ylabel("AUPR (all domain pairs)")
fig.suptitle(f"How well each feature set recovers CATH similarity "
             f"({main[0]['n_domains']} domains, Cα {MAIN:g} Å)", fontsize=11)
fig.tight_layout()
save(fig, "fig1_feature_sets.png")

# ---- Fig 2: long-range K
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (level, title) in zip(axes, LEVELS):
    lv = [r for r in main if r["level"] == level]
    for name in ["OrderedGraphlet-3-4", "NormOrderedGraphlet-3-4"]:
        pts = sorted((int(r["K"]), float(r["aupr"])) for r in lv if r["feature_set"] == name)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[name], linewidth=2,
                marker="o", markersize=5, label=LABEL[name].replace("\n", " "))
    random_line(ax, float(lv[0]["random_aupr"]))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("long-range K")
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("AUPR")
axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
fig.suptitle("Effect of long-range K (only graphlets whose edges all join residues ≥ K apart "
             "in sequence are counted)", fontsize=11)
fig.tight_layout()
save(fig, "fig2_long_range_K.png")

# ---- Fig 3: contact cutoff (sweep set; best K per cutoff for ordered sets)
sweep = [r for r in rows if r["dataset"] == "sweep" and r["pca_scale"] == SCALE]
cutoffs = sorted({float(r["cutoff"]) for r in sweep})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (level, title) in zip(axes, LEVELS):
    for name in SETS[:-1]:
        y = [max(float(r["aupr"]) for r in sweep if r["level"] == level
                 and r["feature_set"] == name and float(r["cutoff"]) == c) for c in cutoffs]
        ax.plot(cutoffs, y, color=COLOR[name], linewidth=2, marker="o", markersize=5,
                label=LABEL[name].replace("\n", " "))
    rnd = [r for r in sweep if r["level"] == level][0]["random_aupr"]
    random_line(ax, float(rnd))
    ax.axvline(MAIN, color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Cα–Cα contact cutoff (Å)")
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("AUPR")
axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
fig.suptitle(f"Sensitivity to the contact cutoff ({sweep[0]['n_domains']} domains that pass "
             f"the network filters at every cutoff; dotted line = main cutoff)", fontsize=11)
fig.tight_layout()
save(fig, "fig3_cutoff.png")

# ---- Fig 4: protein length (fold level)
ls = [r for r in read_tsv("results/evaluation/length_sensitivity.tsv") if r["level"] == "fold"]
feat = [r for r in ls if r["feature_set"] != "length only"]
names = [r["feature_set"] for r in feat]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
rho = [float(r["spearman_vs_dlen"]) for r in feat]
bars = a1.bar(range(len(names)), rho, color=[COLOR[n] for n in names], width=0.75,
              edgecolor="white", linewidth=1.5)
for b, v in zip(bars, rho):
    a1.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2),
                textcoords="offset points", ha="center", va="bottom", fontsize=8)
a1.set_xticks(range(len(names)), [LABEL[n] for n in names], fontsize=7.5)
a1.set_ylabel("Spearman ρ(distance, |Δ length|)")
a1.set_ylim(0, 1)
a1.set_title("Does the distance just track length difference?", fontsize=10)

lo = [r for r in ls if r["feature_set"] == "length only"][0]
allx = [float(r["aupr_all"]) / float(r["random_all"]) for r in feat]
matx = [float(r["aupr_matched"]) / float(r["random_matched"]) for r in feat]
x = range(len(names))
a2.bar([i - 0.19 for i in x], allx, width=0.36, color="#b3b3b3", edgecolor="white",
       linewidth=1.5, label="all pairs")
a2.bar([i + 0.19 for i in x], matx, width=0.36, color="#4d4d4d", edgecolor="white",
       linewidth=1.5, label=f"length-matched pairs (|Δ| ≤ {ev['length_match']} residues)")
for i, (u, v) in enumerate(zip(allx, matx)):
    a2.annotate(f"{u:.1f}", (i - 0.19, u), xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5)
    a2.annotate(f"{v:.1f}", (i + 0.19, v), xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5)
a2.axhline(1, color=MUTED, linestyle="--", linewidth=1)
lo_x = float(lo["aupr_all"]) / float(lo["random_all"])
a2.axhline(lo_x, color=MUTED, linestyle=":", linewidth=1)
a2.annotate(f"length only ({lo_x:.1f}×)", (1, lo_x), xycoords=("axes fraction", "data"),
            xytext=(2, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED)
a2.annotate("random", (1, 1), xycoords=("axes fraction", "data"), xytext=(2, 0),
            textcoords="offset points", va="center", fontsize=8, color=MUTED)
a2.set_xticks(list(x), [LABEL[n] for n in names], fontsize=7.5)
a2.set_ylabel("fold AUPR ÷ random AUPR")
a2.set_title("Fold recognition when length cannot help", fontsize=10)
a2.legend(loc="upper left", fontsize=8)
fig.tight_layout()
save(fig, "fig4_length.png")

# ---- Fig 5: graphlets vs TM-align on the same pairs
cmp_ = read_tsv("results/tmalign/comparison.tsv")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, (level, title) in zip(axes, LEVELS):
    lv = [r for r in cmp_ if r["level"] == level]
    vals = {r["method"]: (float(r["aupr"]), r["K"]) for r in lv}
    bar_panel(ax, vals, float(lv[0]["random_aupr"]), title)
axes[0].set_ylabel("AUPR (same domain pairs)")
fig.suptitle(f"Alignment-free graphlets vs TM-align on a bounded subset "
             f"({cmp_[0]['n_domains']} domains, {int(cmp_[0]['n_pos']) + int(cmp_[0]['n_neg']):,} pairs)",
             fontsize=11)
fig.tight_layout()
save(fig, "fig5_tmalign.png")
print("figures done")
