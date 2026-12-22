# M2026L

Short 2-page Letter manuscript, stress-free CIF coordinates, diagnostic powder XRD peaks, and self-contained publication figures for a metastable plastic-like high-pressure ice antiphase superlattice (**Z = 25/50**, *P*−1, Ice R family).

## Contents

- `manuscript/letter_ja.md` — Japanese 2-page Letter draft (no Abstract, classic Letter format)
- `cifs/` — Stress-free relaxed oxygen-sublattice CIFs (`Z = 50` and matched `Ice R` controls for `SPC/E` and `TIP4P/2005`)
- `data/` — Self-contained offline data tables (`stressfree_summary.json`, `cell_timeseries.csv`, `z25_cluster_hb.json`, `xrd_diagnostic_peaks.csv`)
- `figures/` — White-background publication figures (`fig1_structure.{png,pdf}`, `fig2_stability_xrd.{png,pdf}`)
- `scripts/make_figures.py` — Standalone figure reproduction script (uses only local `data/` and `cifs/`)

## Reproduce Figures

```bash
python3 scripts/make_figures.py
```
