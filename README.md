# M2026L — Ice P

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:368655c7d52264fef8854349c4f1f3f72d52030a/)](https://archive.softwareheritage.org/swh:1:rel:368655c7d52264fef8854349c4f1f3f72d52030a;origin=https://github.com/vitroid/M2026L;visit=swh:1:snp:0055f60fd97f35928845baad9f30d8dd58515d88)

Symmetrized crystallographic coordinates, a GenIce3 unit-cell plugin with explicit four-regular hydrogen-bond pairs, diagnostic powder XRD peaks, publication figures, and automated verification tests for **ice P** ($Z = 25$ primitive / $Z = 50$ body-centered conventional cell, space group $P\bar{1}$), a partially plastic high-pressure ice antiphase superlattice of same-handed ice R slabs.

Start at [`AGENTS.md`](AGENTS.md) or [`llms.txt`](llms.txt) for the machine-readable entry point, source-of-truth hierarchy, explicit non-claims, and verification commands.

## Artifact Map

| Path | Role | License |
| :--- | :--- | :--- |
| `cifs/` | Six symmetrized asymmetric-unit CIFs (`P -1`, 13 sites → $Z = 25$ for ice P; `R -3 :R`, 5 sites → $Z = 21$ for ice R) | CC-BY-4.0 |
| `genice3/iceP.py` | GenIce3 unit-cell plugin with explicit 50-edge, 4-regular, triangle-free hydrogen-bond `pairs` (including cavity water at site 0) | MIT |
| `data/` | Offline tables: `stressfree_summary.json`, `cell_timeseries.csv`, `z25_cluster_hb.json`, `xrd_diagnostic_peaks.csv` | CC-BY-4.0 |
| `scripts/make_figures.py` | Standalone figure-reproduction script using only local `data/` and `cifs/` | MIT |
| `tests/test_claims.py` | Automated verification suite (CIF expansion, GenIce3 graph invariants, XRD cosines/peaks, EN/JA manuscript sync) | MIT |
| `claims.yaml` | Machine-readable assumptions (`A1`–`A5`), model provenance, quantitative claims (`C1`–`C6`), and `non_claims` (`NC1`–`NC4`) | MIT |
| `AGENTS.md` / `llms.txt` | AI-agent and search/RAG primary-source entry points | CC-BY-4.0 |
| `CITATION.cff` / `codemeta.json` | CFF 1.2.0 and CodeMeta 3.0 citation metadata | MIT |
| `manuscript/M2026L-preprint.{tex,pdf}` | English ChemRxiv preprint (AIP/JCP REVTeX single-column `preprint` format) | CC-BY-4.0 |
| `manuscript/M2026L.{tex,pdf}` | English two-column Letter (`reprint` format, shares source with `M2026L-preprint.tex`) | CC-BY-4.0 |
| `manuscript/M2026L_ja.{md,tex,pdf}` | Japanese reading copy and compiled 2-page A4 PDF | CC-BY-4.0 |
| `figures/` | White-background publication figures (`fig1_structure.{png,pdf}`, `fig2_xrd.{png,pdf}`) | CC-BY-4.0 |
| `.github/ISSUE_TEMPLATE/peer-review.yml` | Structured open peer-review form for human and AI reviewers | MIT |

## Verification and Reproduction

```bash
# 1. Run automated claim, CIF, GenIce3 graph, XRD, and EN/JA manuscript-sync tests
uv run --with pyyaml --with gemmi --with numpy --with networkx --with matplotlib \
  python -m unittest discover -s tests -v

# 2. Reproduce publication figures (reads only local data/ and cifs/)
uv run --with numpy --with matplotlib python scripts/make_figures.py
```

### Using `genice3/iceP.py`

In `genice3/iceP.py`, site `0` at `(0.5, 0.5, 0.5)` is the 12-coordinated icosahedral cavity rotor. To satisfy the Bernal–Fowler ice rules across every site for MD initialization, `pairs` bonds site `0` to four tetrahedral neighbors on its cage (`q_rotor = 0.768`, 0 triangles, exact 4-regular 50-edge graph). Because $Z = 25$ is odd, use even supercell replications (e.g., `--rep 2 2 2`) when exact zero net dipole moment is required by depolarization.

## Open Peer Review

Submit verification reports, counterexamples, or discrepancies via [GitHub Issues](https://github.com/vitroid/M2026L/issues/new?template=peer-review.yml).

## Citation

> Masakazu Matsumoto, *Ice P: A Partially Plastic High-Pressure Ice (Z = 25/50) from Supercooled Water* (2026).  
> Repository: <https://github.com/vitroid/M2026L>  
> Permanent archive (ISO/IEC 18670 SWHID, tag `v1.0`): [`swh:1:rel:368655c7d52264fef8854349c4f1f3f72d52030a`](https://archive.softwareheritage.org/swh:1:rel:368655c7d52264fef8854349c4f1f3f72d52030a;origin=https://github.com/vitroid/M2026L;visit=swh:1:snp:0055f60fd97f35928845baad9f30d8dd58515d88)

See [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json) for machine-readable metadata.
