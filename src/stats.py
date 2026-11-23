"""Statistical analysis of the ablation runs.

    python -m src.stats --results results/ablation --reference A_baseline --target E_full

Produces: mean +/- std table, bootstrap 95% CIs, exact McNemar tests
(with Holm correction), and paired t-test / Wilcoxon comparisons across seeds.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score
METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "auc"]

def load_runs(results_dir):
    runs = {}
    for vdir in sorted(Path(results_dir).iterdir()):
        if not vdir.is_dir():
            continue
        seeds = []
        for sdir in sorted(vdir.glob("seed*")):
            if (sdir / "metrics.json").exists() and (sdir / "preds_test.npz").exists():
                d = np.load(sdir / "preds_test.npz")
                with open(sdir / "metrics.json") as f:
                    m = json.load(f)
                seeds.append(dict(seed=m["seed"], y=d["y"], probs=d["probs"], m=m))
        if seeds:
            runs[vdir.name] = seeds
    return runs

def bootstrap(y, P, n_boot, seed=0):
    """Bootstrap the test images; metric = mean over seeds. P has shape (n_seeds, N)."""
    rng = np.random.default_rng(seed)
    N = len(y)
    pred = (P >= 0.5).astype(int)
    acc, f1, auc = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, N, N)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        a, f, u = [], [], []
        for s in range(P.shape[0]):
            pp = pred[s, idx]
            tp = int(((pp == 1) & (yy == 1)).sum())
            fp = int(((pp == 1) & (yy == 0)).sum())
            fn = int(((pp == 0) & (yy == 1)).sum())
            a.append((pp == yy).mean())
            f.append(2 * tp / max(2 * tp + fp + fn, 1))
            u.append(roc_auc_score(yy, P[s, idx]))
        acc.append(np.mean(a)); f1.append(np.mean(f)); auc.append(np.mean(u))
    return dict(accuracy=np.array(acc), f1=np.array(f1), auc=np.array(auc))

def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)

def format_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"

def mcnemar_exact(y, pa, pb):
    """b = A right & B wrong, c = A wrong & B right. Exact two-sided binomial test."""
    ca, cb = pa == y, pb == y
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n = b + c
    p = 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue)
    return b, c, p

def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/ablation")
    ap.add_argument("--reference", default="A_baseline")
    ap.add_argument("--target", default="E_full")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = load_runs(a.results)
    if a.target not in runs or a.reference not in runs:
        raise SystemExit(f"Need finished runs for '{a.reference}' and '{a.target}'. Found: {list(runs)}")
    y = next(iter(runs.values()))[0]["y"]
    for v, ss in runs.items():
        assert all((s["y"] == y).all() for s in ss), f"{v}: test labels differ between runs"

    L = ["# Statistical analysis report", ""]

    # 1) mean +/- std over seeds
    L += ["## 1. Test performance (mean +/- std over seeds, threshold 0.5)", "",
          "| Variant | Seeds | Accuracy | Precision | Recall | Specificity | F1 | AUC | Params (M) | ms/img |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for v, ss in runs.items():
        cells = []
        for k in METRICS:
            vals = np.array([s["m"]["test"][k] for s in ss]) * 100
            cells.append(f"{vals.mean():.2f} +/- {vals.std(ddof=1) if len(vals) > 1 else 0:.2f}")
        params = ss[0]["m"]["params_total"] / 1e6
        lat = np.mean([s["m"]["latency_ms"] for s in ss])
        L.append(f"| {v} | {len(ss)} | " + " | ".join(cells) + f" | {params:.2f} | {lat:.1f} |")

    # 2) bootstrap CIs
    L += ["", f"## 2. Bootstrap 95% confidence intervals ({a.n_boot} resamples of the test images)", "",
          "| Variant | Accuracy (%) | F1 (%) | AUC (%) |", "|---|---|---|---|"]
    boots = {}
    for v, ss in runs.items():
        P = np.stack([s["probs"] for s in ss])
        boots[v] = bootstrap(y, P, a.n_boot)
        c = {k: ci(boots[v][k] * 100) for k in ("accuracy", "f1", "auc")}
        L.append(f"| {v} | " + " | ".join(f"[{c[k][0]:.2f}, {c[k][1]:.2f}]" for k in ("accuracy", "f1", "auc")) + " |")

    # 3) McNemar on seed-averaged (ensemble) predictions, target vs all others
    ens = {v: (np.mean([s["probs"] for s in ss], axis=0) >= 0.5).astype(int) for v, ss in runs.items()}
    others = [v for v in runs if v != a.target]
    res = [mcnemar_exact(y, ens[a.target], ens[v]) for v in others]
    adj = holm(np.array([r[2] for r in res]))
    L += ["", f"## 3. McNemar exact test: {a.target} vs other variants (seed-averaged predictions)", "",
          "b = target correct & other wrong, c = target wrong & other correct.", "",
          "| Compared with | b | c | p-value | p (Holm) | Significant (0.05) |", "|---|---|---|---|---|---|"]
    for v, (b, c, p), pa in zip(others, res, adj):
        L.append(f"| {v} | {b} | {c} | {format_p(p)} | {format_p(pa)} | {'yes' if pa < 0.05 else 'no'} |")

    # 3b) per-seed McNemar target vs reference
    ref_by_seed = {s["seed"]: s for s in runs[a.reference]}
    L += ["", f"### Per-seed McNemar: {a.target} vs {a.reference}", "", "| Seed | b | c | p-value |", "|---|---|---|---|"]
    for s in runs[a.target]:
        r = ref_by_seed.get(s["seed"])
        if r is not None:
            b, c, p = mcnemar_exact(y, (s["probs"] >= 0.5).astype(int), (r["probs"] >= 0.5).astype(int))
            L.append(f"| {s['seed']} | {b} | {c} | {format_p(p)} |")

    # 4) paired tests across seeds
    common = sorted(set(ref_by_seed) & {s["seed"] for s in runs[a.target]})
    L += ["", f"## 4. Paired tests across seeds: {a.target} vs {a.reference} (accuracy)", ""]
    if len(common) >= 2:
        tgt_by_seed = {s["seed"]: s for s in runs[a.target]}
        xa = np.array([tgt_by_seed[k]["m"]["test"]["accuracy"] for k in common])
        xb = np.array([ref_by_seed[k]["m"]["test"]["accuracy"] for k in common])
        t = ttest_rel(xa, xb)
        L.append(f"- Paired t-test over {len(common)} seeds: t = {t.statistic:.3f}, p = {t.pvalue:.4f}")
        if len(common) >= 6:
            w = wilcoxon(xa, xb)
            L.append(f"- Wilcoxon signed-rank: W = {w.statistic:.1f}, p = {w.pvalue:.4f}")
        else:
            L.append(f"- Wilcoxon skipped: only {len(common)} paired seeds available; results would be unreliable with this small sample.")
        L.append(f"- Mean accuracy difference: {100 * (xa - xb).mean():+.2f} percentage points")
    else:
        L.append("- Need at least 2 common seeds.")

    report = "\n".join(L)
    print(report)
    out = Path(a.out) if a.out else Path(a.results).parent / "stats_report.md"
    out.write_text(report)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()