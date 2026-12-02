"""Sensor-Match paper: recompute every test added to the manuscript since the first PFG submission.

The released statistics (results/seed_tests.csv, results/mcnemar_pvalues.csv) cover the pairwise
configuration tests. The resubmission adds tests that are computed from the released per-run results
rather than taken from those files. This script recomputes all of them, so that the paper's statement that
every reported quantity can be recomputed from the released artifacts covers them too.

    python sensor_match_added_tests.py [path/to/results]     (default: ./results)

Reads   results/eurosat_results.csv, results/resisc45_results.csv, results/seed_tests.csv
Writes  results/added_tests.csv  (one row per test) and prints a summary.
Needs   numpy, pandas, scipy.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
SEEDS = [42, 123, 2024, 7, 999]
BUDGETS = ["5", "10", "25", "50", "100", "full"]
BACKBONES = ["resnet50", "swin_b"]


def load(name):
    df = pd.read_csv(os.path.join(RES, name), dtype={"k_shot": str})
    return df[df["augment"].astype(str) == "False"]          # the augmentation tier is never pooled with the main grid


E, R = load("eurosat_results.csv"), load("resisc45_results.csv")
PAIRS = pd.read_csv(os.path.join(RES, "seed_tests.csv"), dtype={"k_shot": str})


def per_seed(df, cid, k, col="test_acc"):
    d = df[(df.config_id == cid) & (df.k_shot == k)].set_index("seed")[col].reindex(SEEDS)
    if d.isna().any():
        raise SystemExit("missing runs for %s, k=%s" % (cid, k))
    return d.to_numpy(float)


def holm(p):
    p = np.asarray(p, float)
    order, adj, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def t_one(x):
    """Two-sided one-sample t-test of the per-seed values against zero, with the unadjusted 95 % CI of the mean."""
    t = stats.ttest_1samp(x, 0.0)
    half = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return float(t.pvalue), float(np.mean(x) - half), float(np.mean(x) + half)


rows = []


def add(family, test, backbone, k, values, p, p_holm, lo=None, hi=None, protocol="fine-tuned", dataset="eurosat"):
    rows.append({"family": family, "test": test, "dataset": dataset, "protocol": protocol, "backbone": backbone, "k_shot": k,
                 "mean": float(np.mean(values)), "ci95_low": lo, "ci95_high": hi, "n_positive_seeds": int((values > 0).sum()),
                 "p": p, "p_holm": float(p_holm)})


# 1. EuroSAT 2 x 2 factorial: main effects and interaction, each Holm-corrected over its 12 budget-backbone cells
def effects(col):
    out = {}
    for bb in BACKBONES:
        for k in BUDGETS:
            S9, S3 = per_seed(E, bb + "_satlas-ms_ms9", k, col), per_seed(E, bb + "_satlas-rgb_rgb3", k, col)
            I9, I3 = per_seed(E, bb + "_imagenet_ms9", k, col), per_seed(E, bb + "_imagenet_rgb3", k, col)
            out[(bb, k, "source")] = 0.5 * ((S9 + S3) - (I9 + I3))
            out[(bb, k, "spectral")] = 0.5 * ((S9 + I9) - (S3 + I3))
            out[(bb, k, "interaction")] = (S9 - S3) - (I9 - I3)      # full difference of differences
    return out


EFF = effects("test_acc")
P = {key: t_one(v) for key, v in EFF.items()}
for name in ("source", "spectral", "interaction"):
    keys = [(bb, k, name) for bb in BACKBONES for k in BUDGETS]
    for key, adj in zip(keys, holm([P[x][0] for x in keys])):
        add("factorial, 12 cells", "E_" + name, key[0], key[1], EFF[key], P[key][0], adj, P[key][1], P[key][2])

# 1b. the stricter alternative: each budget's 45 pairwise tests plus the factorial tests of that budget
for variant, names in (("45 + 2 per budget", None), ("45 + 6 per budget", ("source", "spectral", "interaction"))):
    for k in BUDGETS:
        raw = PAIRS[(PAIRS.dataset == "eurosat") & (PAIRS.k_shot == k)]["p_ttest"].tolist()
        assert len(raw) == 45
        groups = [[(bb, k, n) for bb in BACKBONES] for n in ("source", "spectral", "interaction")] if names is None \
            else [[(bb, k, n) for n in names for bb in BACKBONES]]
        for keys in groups:
            adj = holm(raw + [P[x][0] for x in keys])[45:]
            for key, a in zip(keys, adj):
                add("factorial, " + variant, "E_" + key[2], key[0], k, EFF[key], P[key][0], a)

# 1c. the same factorial under frozen transfer (Stage 1), as in Table S5: effect sizes only
for key, v in effects("frozen_acc").items():
    p, lo, hi = t_one(v)
    rows.append({"family": "factorial, frozen (sizes)", "test": "E_" + key[2], "dataset": "eurosat", "protocol": "frozen",
                 "backbone": key[0], "k_shot": key[1], "mean": float(np.mean(v)), "ci95_low": lo, "ci95_high": hi,
                 "n_positive_seeds": int((v > 0).sum()), "p": p, "p_holm": np.nan})

# 2. calibration: ECE of the sensor-mismatched Sentinel-2 checkpoint minus ImageNet on RESISC45, Holm over 12 cells
keys, vals = [], {}
for bb in BACKBONES:
    for k in BUDGETS:
        vals[(bb, k)] = per_seed(R, bb + "_satlas-rgb_rgb3", k, "ece") - per_seed(R, bb + "_imagenet_rgb3", k, "ece")
        keys.append((bb, k))
ps = [t_one(vals[x])[0] for x in keys]
for key, p, a in zip(keys, ps, holm(ps)):
    add("calibration, 12 cells", "ECE mismatched - ImageNet", key[0], key[1], vals[key], p, a, dataset="resisc45")

# 3. change between the stages (Stage 2 minus Stage 1) of the ImageNet ResNet-50 arms (and, for comparison, the
#    SatlasPretrain ones), Holm over the six budgets of each configuration
for ds, df, cids in (("eurosat", E, ["resnet50_imagenet_rgb3", "resnet50_imagenet_ms9", "resnet50_satlas-rgb_rgb3", "resnet50_satlas-ms_ms9"]),
                     ("resisc45", R, ["resnet50_imagenet_rgb3"])):
    for cid in cids:
        v = {k: per_seed(df, cid, k) - per_seed(df, cid, k, "frozen_acc") for k in BUDGETS}
        ps = [t_one(v[k])[0] for k in BUDGETS]
        for k, p, a in zip(BUDGETS, ps, holm(ps)):
            add("stage change, 6 budgets", "fine-tuned - frozen, " + cid, "resnet50", k, v[k], p, a, protocol="both", dataset=ds)

# 4. the protocol and the conventional comparison (nine-band SatlasPretrain against three-band ImageNet), EuroSAT, k = 5:
#    per-seed consistency under both protocols; fine-tuned p from the released pairwise test, frozen p from the same
#    45-pair Holm family computed on Stage-1 accuracy
cfgs = sorted(E.config_id.unique())
fpairs = [(a, b, stats.ttest_rel(per_seed(E, a, "5", "frozen_acc"), per_seed(E, b, "5", "frozen_acc")).pvalue)
          for a, b in itertools.combinations(cfgs, 2)]
fadj = holm([x[2] for x in fpairs])
for bb in BACKBONES:
    s9, i3 = bb + "_satlas-ms_ms9", bb + "_imagenet_rgb3"
    fz = per_seed(E, s9, "5", "frozen_acc") - per_seed(E, i3, "5", "frozen_acc")
    ft = per_seed(E, s9, "5") - per_seed(E, i3, "5")
    fh = [(p, h) for (a, b, p), h in zip(fpairs, fadj) if {a, b} == {s9, i3}][0]
    pair = PAIRS[(PAIRS.dataset == "eurosat") & (PAIRS.k_shot == "5") & (PAIRS.config_a.isin([s9, i3])) & (PAIRS.config_b.isin([s9, i3]))].iloc[0]
    add("protocol", "frozen: Satlas MS9 - ImageNet RGB (45-pair family on Stage-1 accuracy)", bb, "5", fz, float(fh[0]), float(fh[1]),
        protocol="frozen")
    add("protocol", "fine-tuned: Satlas MS9 - ImageNet RGB (released pairwise test)", bb, "5", ft,
        float(pair.p_ttest), float(pair.p_ttest_holm))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(RES, "added_tests.csv"), index=False)

# ---------------------------------------------------------------- summary, in the terms the manuscript uses
def count(family, test):
    d = out[(out.family == family) & (out.test == test)]
    sig = d[d.p_holm < 0.05]
    return len(sig), ", ".join("%s k=%s" % (r.backbone, r.k_shot) for r in sig.itertuples())


print("EuroSAT factorial after fine-tuning, Holm over 12 cells (Section 4.2):")
for name in ("source", "spectral", "interaction"):
    n, where = count("factorial, 12 cells", "E_" + name)
    print("  E_%-11s significant in %2d of 12  %s" % (name, n, where))
print("  stricter families (Online Resource 1, Section S1.6):")
for fam in ("factorial, 45 + 2 per budget", "factorial, 45 + 6 per budget"):
    print("   ", fam[11:], {n: count(fam, "E_" + n)[0] for n in ("source", "spectral", "interaction")})
k5 = out[(out.family == "factorial, 12 cells") & (out.k_shot == "5")]
for r in k5.itertuples():
    print("  k=5 %-8s %-14s %+.1f points (unadjusted 95 %% CI %.1f to %.1f)" % (r.backbone, r.test, 100 * r.mean,
                                                                          100 * r.ci95_low, 100 * r.ci95_high))
d = out[out.family == "calibration, 12 cells"]
print("RESISC45 calibration gap (Section 4.4): positive in every seed in %d of 12 cells; max Holm p = %.1e"
      % ((d.n_positive_seeds == 5).sum(), d.p_holm.max()))
for cid in ("resnet50_imagenet_ms9", "resnet50_imagenet_rgb3"):
    d = out[(out.family == "stage change, 6 budgets") & (out.dataset == "eurosat") & (out.test == "fine-tuned - frozen, " + cid)]
    print("Fine-tuning gain of %s on EuroSAT (Section 4.5):" % cid)
    for r in d.itertuples():
        print("  k=%-4s %+.1f points  Holm p = %.3f  seeds losing: %d of 5" % (r.k_shot, 100 * r.mean, r.p_holm, 5 - r.n_positive_seeds))
d = out[out.family == "protocol"]
for r in d.itertuples():
    print("Protocol, %s, %s: %+.1f points, positive in %d of 5 seeds, Holm p = %.3f" % (r.backbone, r.test, 100 * r.mean,
                                                                                         r.n_positive_seeds, r.p_holm))
print("Wrote", os.path.join(RES, "added_tests.csv"), "(%d rows)" % len(out))
