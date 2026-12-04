"""Graphlets vs TM-align on the same bounded subset of domain pairs.

Run from the project folder:  pixi run compare-tmalign
Reads:  results/tmalign/{subset,pairs}.tsv, results/evaluation/results.tsv (best K per level),
        data/processed/{graphlets,ordered_graphlets,network_measures}/<domain>.tsv
TM-align distance = 1 - TM-score (tmalign.normalise: shorter / longer / average).
Graphlet distances: same GRAFENE steps as evaluate.py (evaluation_lib), PCA fitted on the
subset, main cutoff, main PCA setting; ordered sets use the best K per level from results.tsv.
Writes: results/tmalign/comparison.tsv  AUPR/AUROC per method x CATH level (same pairs)
        results/tmalign/agreement.tsv   Spearman rho between TM-score and graphlet similarity
        results/tmalign/runtime.tsv     TM-align time on the subset and extrapolated
"""
import csv
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from evaluation_lib import level_targets, load_features, pca_distance, read_tsv  # noqa: E402

full = yaml.safe_load(open("config/config.yaml"))
ev, tcfg = full["evaluation"], full["tmalign"]
MAIN = full["network"]["cutoff"]
SCALE = ev["pca_scale"][0] if isinstance(ev["pca_scale"], list) else ev["pca_scale"]
OUT = Path("results/tmalign")


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(rows)


meta = read_tsv(OUT / "subset.tsv")
domains = [m["domain"] for m in meta]
idx = {d: i for i, d in enumerate(domains)}
n = len(domains)
iu = np.triu_indices(n, k=1)

# ---- TM-score matrix
tm, secs = np.full((n, n), np.nan), []
for r in read_tsv(OUT / "pairs.tsv"):
    a, b = idx[r["domain_a"]], idx[r["domain_b"]]
    ta, tb, la, lb = float(r["tm_a"]), float(r["tm_b"]), int(r["len_a"]), int(r["len_b"])
    s = {"shorter": ta if la <= lb else tb, "longer": tb if la <= lb else ta,
         "average": (ta + tb) / 2}[tcfg["normalise"]]
    tm[a, b] = tm[b, a] = s
    secs.append(float(r["seconds"]))
if np.isnan(tm[iu]).any():
    raise SystemExit(f"{int(np.isnan(tm[iu]).sum())} pairs missing: run tmalign-subset first")

# ---- graphlet / network distances (same steps as evaluate.py)
best = {}
for r in read_tsv("results/evaluation/results.tsv"):
    if (r["dataset"] == "main" and float(r["cutoff"]) == MAIN and r["pca_scale"] == str(SCALE)
            and r["K"] != ""):
        key = (r["feature_set"], r["level"])
        if key not in best or float(r["aupr"]) > best[key][1]:
            best[key] = (int(r["K"]), float(r["aupr"]))
feat = load_features(domains, cutoffs=[MAIN])
targets = level_targets(meta, iu)

rows, dist = [], {}
for level, (y, keep) in targets.items():
    methods = [("TM-align", "", 1 - tm)]
    for name in ["Existing-all", "Graphlet-3-4", "NormGraphlet-3-4",
                 "OrderedGraphlet-3-4", "NormOrderedGraphlet-3-4"]:
        K = best[(name, level)][0] if name.startswith(("Ordered", "NormOrdered")) else None
        D, _, _ = pca_distance(feat[(name, MAIN, K)], SCALE, ev)
        methods.append((name, "" if K is None else K, D))
        dist[(name, level)] = (K, D)
    for name, K, D in methods:
        s, t = -D[iu][keep], y[keep]
        rows.append({"level": level, "method": name, "K": K, "n_domains": n,
                     "aupr": round(average_precision_score(t, s), 4),
                     "auroc": round(roc_auc_score(t, s), 4),
                     "random_aupr": round(t.mean(), 4), "n_pos": int(t.sum()), "n_neg": int((~t).sum())})
write(OUT / "comparison.tsv", rows)

# ---- agreement: does graphlet similarity rank pairs like TM-score? (all pairs)
agree = []
for name in ["Existing-all", "NormGraphlet-3-4", "NormOrderedGraphlet-3-4"]:
    K, D = dist[(name, "fold")]
    rho = spearmanr(tm[iu], 1 - D[iu]).statistic
    agree.append({"method": name, "K": "" if K is None else K, "spearman_rho": round(float(rho), 4),
                  "n_pairs": len(iu[0])})
write(OUT / "agreement.tsv", agree)

# ---- runtime
n_all = len(read_tsv("metadata/domains.tsv"))
per_pair = float(np.mean(secs))
runtime = [{"pairs": len(secs), "tmalign_cpu_hours": round(sum(secs) / 3600, 3),
            "seconds_per_pair": round(per_pair, 4), "all_domains": n_all,
            "all_pairs": n_all * (n_all - 1) // 2,
            "tmalign_cpu_hours_all_pairs": round(per_pair * n_all * (n_all - 1) / 2 / 3600, 1)}]
write(OUT / "runtime.tsv", runtime)

# ---- summary
print(f"{n} domains, {len(iu[0]):,} pairs; TM-score normalised by the {tcfg['normalise']} domain")
for level in targets:
    lv = [r for r in rows if r["level"] == level]
    print(f"\n{level}  (random AUPR = {lv[0]['random_aupr']})")
    for r in lv:
        k = f" (K = {r['K']})" if r["K"] != "" else ""
        print(f"  {r['method']:<26} AUPR {r['aupr']:.3f}  AUROC {r['auroc']:.3f}{k}")
print("\nSpearman rho, TM-score vs graphlet similarity (all pairs):")
for a in agree:
    print(f"  {a['method']:<26} {a['spearman_rho']:.3f}")
rt = runtime[0]
print(f"\nTM-align: {rt['seconds_per_pair'] * 1000:.0f} ms per pair, {rt['tmalign_cpu_hours']} CPU h here; "
      f"all {rt['all_pairs']:,} pairs would take ~{rt['tmalign_cpu_hours_all_pairs']} CPU h")
