# Sensor Match Dominates Pretraining Source in Geospatial Foundation Model Transfer: Unbundling Domain Pretraining from Spectral Richness Under Limited Labels

Code, data and figures for the paper of the same name, submitted to *PFG – Journal of
Photogrammetry, Remote Sensing and Geoinformation Science*.

The study crosses two backbones (ResNet-50, Swin-B), three pretraining sources
(SatlasPretrain, ImageNet, random initialization), two input configurations
(3-band RGB, 9-band multispectral), six label budgets and five seeds, on EuroSAT
and NWPU-RESISC45: 510 runs under one fixed protocol.

Every number reported in the paper can be recomputed from these files without retraining.

## Usage

The figures drawn from the released results (Figs. 2 and 5; Online Resource 1, Figs. S1 to S4
and S6) are regenerated with

```bash
pip install numpy pandas matplotlib
python make_figures.py .        # writes figures/fig1.png to fig8.png
```

The study itself is re-run with `SensorMatchStudy.ipynb` on a Colab GPU runtime, with the
cells executed in order; all settings are in its configuration cell (section 1).

## Contents

| Path | Contents |
|---|---|
| `SensorMatchStudy.ipynb` | The full study: configuration, source modules, test suite, grid runner, analysis |
| `make_figures.py` | Rebuilds Figs. 2 and 5 and Online Resource 1, Figs. S1 to S4 and S6 from `results/` |
| `fig_s5.py` | Rebuilds Online Resource 1, Fig. S5 from the per-run curve images in the release |
| `sensor_match_added_tests.py` | Recomputes the tests derived from the per-run results (factorial effects, calibration gap, stage changes, protocol comparison); writes `results/added_tests.csv` |
| `swin_init/` | AVX-512 starting values of the randomly initialized nine-band Swin-B, applied by `match_avx512.py` so its starting weights are identical on any processor (Online Resource 1, Section S1.8); `make.py` regenerates them |
| `results/` | One row per run for all 510 runs, plus the statistical tests and derived analyses |
| `derived/` | Aggregated tables used to typeset the paper |
| `splits/` | The fixed NWPU-RESISC45 70/15/15 split (seed 42) |
| `confusion/` | Seed-42 confusion matrices at full labels for the best configuration on each dataset, as discussed in the error analysis |
| `environment.txt` | Software versions under which the grid ran |

### results/

- `eurosat_results.csv`, `resisc45_results.csv`: every run, with all six metrics at both
  stages, the epochs and optimizer steps taken, split hashes, GPU and timings
- `seed_tests.csv`: 396 seed-level comparisons (Wilcoxon, paired t, Holm)
- `mcnemar_pvalues.csv`: McNemar and Jaccard for all 66 pairs at every budget, seed 42
- `per_class_f1.csv`: per-class F1 for every run and stage
- `factorial_eurosat.csv`, `label_efficiency.csv`, `synthesis_deltas.csv`,
  `frozen_vs_finetuned.csv`: the derived analyses
- `min_steps_sweep.csv`: the pilot sweep that fixed the 300/200 optimizer-step floor
- `added_tests.csv`: the tests derived from the per-run results (`sensor_match_added_tests.py`)
- `dataset_summary.csv`, `dataset_summary.md`: per-class split counts

## Notes

Per-epoch validation histories were not stored as numbers. Online Resource 1, Fig. S5 is therefore
read off the per-run curve images in the release (`fig_s5.py`); the values agree with the best
validation accuracies logged in `results/` to within 0.001. The other result figures are produced
by `make_figures.py`.

EuroSAT uses the dataset's own released split; the hash of each split is recorded on
every result row. NWPU-RESISC45 uses the split in `splits/`.

## Datasets

- EuroSAT: Helber et al. (2019)
- NWPU-RESISC45: Cheng et al. (2017)
- SatlasPretrain checkpoints: Bastani et al. (2023)
