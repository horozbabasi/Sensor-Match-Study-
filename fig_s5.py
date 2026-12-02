"""Training-curve figure of Online Resource 1 (Fig. S5): validation accuracy per epoch, EuroSAT, full labels, seed 42.

The training script saved each run's curves as an image (logs/curves_eurosat_<config>_full_42.png in the release) but
did not store the per-epoch values as numbers. This script reads the validation line (orange) off three of those
images and redraws them in one figure. The values read off agree with the best validation accuracies logged in
results/eurosat_results.csv (best_val_acc_stage1/2) to within 0.001.

    python fig_s5.py <logs folder> [out.png]

Needs numpy, matplotlib and pillow.
"""
import os
import sys

import numpy as np
from PIL import Image

RUNS = [("swin_b_satlas-ms_ms9", "Swin-B / Satlas-MS / 9-band", "#b03a2e"),
        ("swin_b_imagenet_rgb3", "Swin-B / ImageNet / 3-band", "#1f618d"),
        ("resnet50_scratch_ms9", "ResNet-50 / Scratch / 9-band", "#7f8c8d")]


def runs(mask_col):
    idx = np.nonzero(mask_col)[0]
    if idx.size == 0:
        return []
    out, start = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b != a + 1:
            out.append((start, a))
            start = b
    out.append((start, idx[-1]))
    return out


def digitize(path, y0, ystep, n_epochs=25):
    """Validation accuracy at each epoch from the left (accuracy) panel of a saved curve image. y0 and ystep are the
    lowest y tick and the tick spacing printed on that panel."""
    im = np.asarray(Image.open(path).convert("RGB")).astype(int)
    im = im[:, : im.shape[1] // 2]
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    dark = (r + g + b) < 200
    H, W = dark.shape
    cols = np.nonzero(dark.sum(axis=0) > 0.45 * H)[0]
    rows = np.nonzero(dark.sum(axis=1) > 0.45 * W)[0]
    xl, xr, yt, yb = cols.min(), cols.max(), rows.min(), rows.max()
    ytk = [(a + c) / 2 for a, c in runs(dark[:, xl - 4])]          # tick marks just outside the spines
    xtk = [(a + c) / 2 for a, c in runs(dark[yb + 4, :])]
    py = np.polyfit(ytk, [y0 + i * ystep for i in range(len(ytk))][::-1], 1)
    px = np.polyfit(xtk, [5 * i for i in range(len(xtk))], 1)
    ex = lambda e: (e - px[1]) / px[0]
    orange = (r > 190) & (g > 70) & (g < 190) & (b < 110) & (r - b > 110)
    orange[: yt + 2] = False
    orange[yb - 1:] = False
    orange[:, : xl + 2] = False
    orange[:, xr - 1:] = False
    centre, prev = {}, None                     # trace the line from the right edge, where there is no legend
    for c in range(int(ex(n_epochs - 1)) + 3, int(ex(0)) - 4, -1):
        cand = [((a + d) / 2, a, d) for a, d in runs(orange[:, c])]
        if not cand:
            continue
        pick = min(cand, key=lambda t: abs(t[0] - prev)) if prev is not None else max(cand, key=lambda t: t[2] - t[1])
        if prev is not None and abs(pick[0] - prev) > 60:
            continue
        centre[c] = pick[0]
        prev = pick[0]
    xs = np.array(sorted(centre))
    ys = np.array([centre[c] for c in xs])
    dx = abs(ex(1) - ex(0))
    vals = []
    for e in range(n_epochs):                   # each vertex from the two straight segments meeting there
        xe, est = ex(e), []
        for lo, hi in ((-0.85, -0.2), (0.2, 0.85)):
            sel = (xs >= xe + lo * dx) & (xs <= xe + hi * dx)
            if sel.sum() >= 4:
                est.append(np.polyval(np.polyfit(xs[sel], ys[sel], 1), xe))
        vals.append(float(np.polyval(py, np.mean(est))))
    return vals


# lowest y tick and tick spacing printed on each run's accuracy panel (read from the images)
TICKS = {"swin_b_satlas-ms_ms9": (0.86, 0.02), "swin_b_imagenet_rgb3": (0.84, 0.02), "resnet50_scratch_ms9": (0.2, 0.1)}


def main():
    logs = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "fig_s5.png"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.9, 4.29), dpi=200)
    e1, e2 = list(range(1, 16)), list(range(16, 26))
    for cid, label, colour in RUNS:
        v = digitize(os.path.join(logs, "curves_eurosat_%s_full_42.png" % cid), *TICKS[cid])
        print("%-24s stage 1 best %.4f (epoch %d), stage 2 best %.4f (epoch %d)" % (
            cid, max(v[:15]), int(np.argmax(v[:15])), max(v[15:]), int(np.argmax(v[15:]))))
        ax.plot(e1, v[:15], color=colour, lw=1.8, label=label)
        ax.plot([15, 16], v[14:16], color=colour, lw=1.8, alpha=0.45)
        ax.plot(e2, v[15:], color=colour, lw=1.8)
    ax.axvline(15.5, color="black", ls="--", lw=1.4)
    ax.text(15.35, 0.47, "Stage 1 → Stage 2\n(backbone unfrozen)", ha="right", va="bottom", fontsize=7.5)
    ax.set_xlim(-0.2, 26.2)
    ax.set_xticks(range(0, 26, 5))
    ax.set_ylim(0.33, 1.03)
    ax.set_ylabel("validation accuracy")
    ax.set_xlabel("epoch (Stage 1: 1–15, Stage 2: 16–25)")
    ax.grid(True, color="#ebebeb", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
