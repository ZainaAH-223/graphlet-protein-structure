"""Disorder extension, step 3: do residue graphlet features recognise disorder beyond degree?

Run from the project folder:  pixi run extension-analysis   (Snakemake rule: extension_analysis)
Reads:  metadata/idp_proteins.tsv, data/processed/extension/<acc>.tsv (extension_residues.py)
Writes: results/extension/
  predictors.tsv     AUROC / AUPR / F-max of each disorder predictor vs DisProt, with 95% CIs
  differences.tsv    paired differences (with GDV minus without), with 95% CIs
  cond_folded.tsv    how disordered each predictor rates ordered / conditionally folded /
                     low-pLDDT disordered residues (median percentile)
  coefficients.tsv   standardised logistic-regression weights of the degree + GDV model
  degree_control.tsv AUROC of graphlet shape among residues with the same degree (95% CIs)
  degree_profiles.tsv  orbit proportions, disordered minus ordered, at each degree
  fig_ext_predictors.png, fig_ext_cond_folded.png, fig_ext_degree_control.png

Design (CAID-style evaluation; Necci et al. 2021):
  reference   DisProt disordered residues = positive, all other residues = negative
  predictors  FoldIndex (sequence only; Prilusky et al. 2005), 1 - pLDDT (AlphaFold-disorder;
              Piovesan et al. 2022) and degree (contact count) are used directly as scores;
              degree + GDV and pLDDT + GDV are logistic regressions (Newaz et al. 2020) on
              residue node orbits (graphlet degree vectors; Milenković & Pržulj 2008).
  window      network features are log(1 + count), averaged over a window centred on each
              residue (AlphaFold-disorder smooths RSA over 25 residues; applying the same
              window to network features is our choice).
  validation  cross-validation with whole proteins held out (GroupKFold), so no protein is in
              both the training and the test set. Paired comparisons (with vs without GDV) put
              both sides through the same cross-validated logistic regression.
  metrics     AUROC, AUPR and F-max (CAID) over all residues; 95% CIs from bootstrapping
              proteins.
  degree      (planned degree control) graphlet *shape* = each residue's orbit counts divided by
  control     their total (count / total, as the Norm feature sets of the core analysis); a
              cross-validated logistic regression on shape is evaluated only among residues
              with the same degree, where contact count cannot help. Degrees with fewer than
              extension.degree_bin_min residues (or < 50 of either class) are skipped (own choice).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

full = yaml.safe_load(open("config/config.yaml"))
cfg = full["extension"]
HI, LO, WIN = cfg["plddt_ordered"], cfg["plddt_disordered"], cfg["window"]
rng = np.random.default_rng(full["seed"])
IN, OUT = Path("data/processed/extension"), Path("results/extension")
OUT.mkdir(parents=True, exist_ok=True)
ORB = [f"o{i}" for i in range(1, 15)]          # o0 = degree, kept separately
# ORCA node orbits of 2-4-node graphlets (Pržulj 2007 numbering)
ORBIT_NAME = ["edge (degree)", "3-path end", "3-path middle", "triangle", "4-path end",
              "4-path middle", "star leaf", "star centre", "4-cycle", "paw tail",
              "paw triangle", "paw centre", "diamond side", "diamond hub", "4-clique"]


def window_mean(x, w):
    """Mean over a window of w residues centred on each residue (clipped at the ends)."""
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    n, h = len(x), w // 2
    lo, hi = np.clip(np.arange(n) - h, 0, n), np.clip(np.arange(n) + h + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo).reshape(-1, *([1] * (x.ndim - 1)))


# ---- residues of all proteins
acc = [p["acc"] for p in csv.DictReader(open("metadata/idp_proteins.tsv"), delimiter="\t")]
cols = {k: [] for k in ["protein", "y", "plddt", "foldindex", "degree", "gdv", "raw"]}
for g, a in enumerate(acc):
    rows = list(csv.DictReader(open(IN / f"{a}.tsv"), delimiter="\t"))
    deg = np.log1p(np.array([float(r["degree"]) for r in rows]))
    gdv = np.log1p(np.array([[float(r[o]) for o in ORB] for r in rows]))
    cols["protein"].append(np.full(len(rows), g))
    cols["y"].append(np.array([int(r["disprot"]) for r in rows]))
    cols["plddt"].append(np.array([float(r["plddt"]) for r in rows]))
    cols["foldindex"].append(np.array([float(r["foldindex"]) for r in rows]))
    cols["degree"].append(window_mean(deg, WIN))
    cols["gdv"].append(window_mean(gdv, WIN))
    cols["raw"].append(np.array([[float(r[f"o{i}"]) for i in range(15)] for r in rows]))
d = {k: np.concatenate(v) for k, v in cols.items()}
y, groups = d["y"], d["protein"]
print(f"{len(acc)} proteins, {len(y):,} residues, {y.mean():.1%} DisProt-disordered; "
      f"window {WIN}, {cfg['cv_folds']}-fold CV by protein, {cfg['bootstrap']} bootstraps")


def cv_scores(X):
    """Out-of-fold P(disordered) from logistic regression, whole proteins held out."""
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=cfg["cv_folds"]).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


# higher score = more disordered
deg1 = d["degree"].reshape(-1, 1)
pl1 = d["plddt"].reshape(-1, 1)
scores = {                                     # published predictors, used as they are
    "FoldIndex": -d["foldindex"],
    "1 - pLDDT": -d["plddt"],
    "Degree": -d["degree"],
    # logistic regressions (cross-validated); the GDV-only model shows what graphlets
    # recover without being given the contact count
    "GDV only": cv_scores(d["gdv"]),
    "Degree + GDV": cv_scores(np.hstack([deg1, d["gdv"]])),
    "pLDDT + GDV": cv_scores(np.hstack([pl1, deg1, d["gdv"]])),
}
# For the paired comparisons, the baselines go through the same cross-validated logistic
# regression, so both sides are pooled across folds in the same way (like with like).
models = {"Degree (model)": cv_scores(deg1), "pLDDT + degree (model)": cv_scores(np.hstack([pl1, deg1]))}


def fmax(t, s):
    p, r, _ = precision_recall_curve(t, s)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(f.max())


def metrics(t, s):
    return roc_auc_score(t, s), average_precision_score(t, s), fmax(t, s)


# ---- bootstrap over proteins (same resamples for every predictor, so differences are paired)
by_prot = [np.where(groups == g)[0] for g in range(len(acc))]
allsc = {**scores, **models}
boot = {k: [] for k in allsc}
for _ in range(cfg["bootstrap"]):
    idx = np.concatenate([by_prot[g] for g in rng.integers(0, len(acc), len(acc))])
    for k, s in allsc.items():
        boot[k].append(metrics(y[idx], s[idx]))
boot = {k: np.array(v) for k, v in boot.items()}
NAMES = ["auroc", "aupr", "fmax"]

rows = []
for k, s in scores.items():
    m = metrics(y, s)
    row = {"predictor": k}
    for i, n in enumerate(NAMES):
        lo, hi = np.percentile(boot[k][:, i], [2.5, 97.5])
        row.update({n: round(m[i], 4), f"{n}_lo": round(lo, 4), f"{n}_hi": round(hi, 4)})
    rows.append(row)
rows.append({"predictor": "random", "auroc": 0.5, "aupr": round(y.mean(), 4)})
diffs = []
for a, b in [("Degree + GDV", "Degree (model)"), ("pLDDT + GDV", "pLDDT + degree (model)")]:
    for i, n in enumerate(NAMES):
        delta = boot[a][:, i] - boot[b][:, i]
        diffs.append({"comparison": f"{a} minus {b}", "metric": n,
                      "difference": round(metrics(y, allsc[a])[i] - metrics(y, allsc[b])[i], 4),
                      "lo": round(np.percentile(delta, 2.5), 4),
                      "hi": round(np.percentile(delta, 97.5), 4)})

# ---- conditionally folded residues (Alderson et al. 2023): where does each predictor put them?
groups3 = {"ordered (not DisProt, pLDDT > 70)": (y == 0) & (d["plddt"] > HI),
           f"conditionally folded (DisProt, pLDDT ≥ {HI})": (y == 1) & (d["plddt"] >= HI),
           f"disordered, low pLDDT (DisProt, pLDDT < {LO})": (y == 1) & (d["plddt"] < LO)}
pct = {k: (rankdata(s) - 1) / (len(s) - 1) for k, s in scores.items()}   # 0 = most ordered
cf = [{"predictor": k, "group": gname, "n": int(mask.sum()),
       "median_percentile": round(float(np.median(pct[k][mask])), 3)}
      for k in scores for gname, mask in groups3.items()]

# ---- which orbits carry the signal (degree + GDV model fitted on all residues)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
model.fit(np.hstack([deg1, d["gdv"]]), y)
coef = [{"feature": f, "weight": round(float(w), 4)}
        for f, w in zip(["degree"] + ORB, model[-1].coef_[0])]


# ---- degree control: graphlet shape among residues with the same degree
raw = d["raw"]
shape = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1)   # orbit proportions
shape_score = cv_scores(shape)
rdeg = raw[:, 0].astype(int)
bins = [k for k in np.unique(rdeg) if (rdeg == k).sum() >= cfg["degree_bin_min"]
        and ((rdeg == k) & (y == 1)).sum() >= 50 and ((rdeg == k) & (y == 0)).sum() >= 50]
dc_boot = {k: [] for k in bins}
for _ in range(cfg["bootstrap"]):
    idx = np.concatenate([by_prot[g] for g in rng.integers(0, len(acc), len(acc))])
    for k in bins:
        m = idx[rdeg[idx] == k]
        if 0 < y[m].sum() < len(m):
            dc_boot[k].append(roc_auc_score(y[m], shape_score[m]))
dc, prof = [], []
for k in bins:
    m = rdeg == k
    lo, hi = np.percentile(dc_boot[k], [2.5, 97.5])
    dc.append({"degree": int(k), "residues": int(m.sum()), "frac_disordered": round(y[m].mean(), 3),
               "auroc_shape": round(roc_auc_score(y[m], shape_score[m]), 4),
               "auroc_lo": round(lo, 4), "auroc_hi": round(hi, 4)})
    diff = shape[m & (y == 1)].mean(axis=0) - shape[m & (y == 0)].mean(axis=0)
    prof.append({"degree": int(k), **{f"o{i}": round(100 * v, 2) for i, v in enumerate(diff)}})


def write(name, data):
    keys = list(dict.fromkeys(k for r in data for k in r))
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", lineterminator="\n", restval="")
        w.writeheader(); w.writerows(data)


write("predictors.tsv", rows)
write("differences.tsv", diffs)
write("cond_folded.tsv", cf)
write("coefficients.tsv", coef)
write("degree_control.tsv", dc)
write("degree_profiles.tsv", prof)

# ---- figures
COLOR = {"FoldIndex": "#257de0", "1 - pLDDT": "#f47230", "Degree": "#00b894",
         "GDV only": "#f2a600", "Degree + GDV": "#ee7fac", "pLDDT + GDV": "#008a17"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e5e5e5",
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, n, title in zip(axes, ["auroc", "aupr"], ["AUROC", "AUPR"]):
    pr = [r for r in rows if r["predictor"] != "random"]
    x = range(len(pr))
    v = [r[n] for r in pr]
    err = [[r[n] - r[f"{n}_lo"] for r in pr], [r[f"{n}_hi"] - r[n] for r in pr]]
    ax.bar(x, v, yerr=err, capsize=3, color=[COLOR[r["predictor"]] for r in pr],
           edgecolor="white", linewidth=1.5, error_kw={"elinewidth": 1, "ecolor": "#666666"})
    for i, val in enumerate(v):
        ax.annotate(f"{val:.3f}", (i, err[1][i] + val), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=8)
    base = 0.5 if n == "auroc" else float(y.mean())
    ax.axhline(base, color="#666666", linestyle="--", linewidth=1)
    ax.annotate("random", (1, base), xycoords=("axes fraction", "data"), xytext=(2, 0),
                textcoords="offset points", va="center", fontsize=8, color="#666666")
    ax.set_xticks(list(x), [r["predictor"].replace(" + ", "\n+ ") for r in pr], fontsize=8)
    ax.set_title(f"{title} vs DisProt (95% CI over proteins)", fontsize=10)
    ax.set_ylim(0, 1)
fig.suptitle(f"Recognising DisProt-disordered residues in AlphaFold contact networks "
             f"({len(acc)} proteins, {len(y):,} residues)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_ext_predictors.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
gn = list(groups3)
gcol = ["#b3b3b3", "#6a4ce2", "#4d4d4d"]
width = 0.26
for j, (gname, mask) in enumerate(groups3.items()):
    data = [pct[k][mask] for k in scores]
    pos = [i + (j - 1) * width for i in range(len(scores))]
    bp = ax.boxplot(data, positions=pos, widths=width * 0.85, showfliers=False,
                    patch_artist=True, medianprops={"color": "white", "linewidth": 1.5})
    for b in bp["boxes"]:
        b.set(facecolor=gcol[j], edgecolor="white")
    ax.plot([], [], color=gcol[j], linewidth=8, label=f"{gname}  (n = {int(mask.sum()):,})")
ax.set_xticks(range(len(scores)), [k.replace(" + ", "\n+ ") for k in scores], fontsize=8)
ax.set_ylabel("predicted disorder (percentile)")
ax.set_ylim(0, 1)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
ax.set_title("Where do conditionally folded residues sit? (Alderson et al. 2023)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_ext_cond_folded.png")
plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
x = range(len(dc))
v = [r["auroc_shape"] for r in dc]
err = [[r["auroc_shape"] - r["auroc_lo"] for r in dc], [r["auroc_hi"] - r["auroc_shape"] for r in dc]]
a1.bar(x, v, yerr=err, capsize=3, color="#ee7fac", edgecolor="white", linewidth=1.5,
       error_kw={"elinewidth": 1, "ecolor": "#666666"})
for i, r in enumerate(dc):
    a1.annotate(f"{r['auroc_shape']:.2f}", (i, r["auroc_hi"]), xytext=(0, 2),
                textcoords="offset points", ha="center", fontsize=8)
a1.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
a1.annotate("random", (1, 0.5), xycoords=("axes fraction", "data"), xytext=(2, 0),
            textcoords="offset points", va="center", fontsize=8, color="#666666")
a1.set_xticks(list(x), [f"{r['degree']}\n{r['residues']:,}\n{r['frac_disordered']:.0%}" for r in dc],
              fontsize=7.5)
a1.set_xlabel("degree  /  residues  /  % DisProt-disordered", fontsize=8)
a1.set_ylabel("AUROC of graphlet shape")
a1.set_ylim(0, 1)
a1.set_title("Same number of contacts: does the wiring differ?", fontsize=10)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#e5e5e5", "#f47230"])
M = np.array([[r[f"o{i}"] for i in range(1, 15)] for r in prof])
lim = np.abs(M).max()
im = a2.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
a2.set_yticks(range(len(prof)), [str(r["degree"]) for r in prof], fontsize=8)
a2.set_ylabel("degree")
a2.set_xticks(range(14), ORBIT_NAME[1:], rotation=45, ha="right", fontsize=8)
a2.grid(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if abs(M[i, j]) >= 1:
            a2.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.5, color="#191919")
fig.colorbar(im, ax=a2, label="disordered − ordered (percentage points)")
a2.set_title("Orbit proportions: disordered minus ordered residues", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_ext_degree_control.png")
plt.close(fig)

# ---- summary
print(f"\n{'predictor':<16}{'AUROC':>16}{'AUPR':>16}{'F-max':>8}   (random AUPR {y.mean():.3f})")
for r in rows[:-1]:
    print(f"{r['predictor']:<16}{r['auroc']:>7.3f} [{r['auroc_lo']:.3f}-{r['auroc_hi']:.3f}]"
          f"{r['aupr']:>7.3f} [{r['aupr_lo']:.3f}-{r['aupr_hi']:.3f}]{r['fmax']:>8.3f}")
print("\nadded by graphlets (95% CI):")
for r in diffs:
    print(f"  {r['comparison']:<44}{r['metric']:<7}{r['difference']:+.3f}  [{r['lo']:+.3f}, {r['hi']:+.3f}]")
print("\ndegree control: AUROC of graphlet shape among residues with the same degree")
for r in dc:
    print(f"  degree {r['degree']:>2}: {r['residues']:>6,} residues, {r['frac_disordered']:.0%} disordered, "
          f"AUROC {r['auroc_shape']:.3f} [{r['auroc_lo']:.3f}-{r['auroc_hi']:.3f}]")
print("\nmedian predicted-disorder percentile:")
for k in scores:
    print(f"  {k:<14}" + "  ".join(f"{r['median_percentile']:.2f}" for r in cf if r["predictor"] == k)
          + "   (ordered / conditionally folded / low-pLDDT disordered)")
