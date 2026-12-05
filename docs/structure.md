# Project structure

| Folder | What goes in it | Rule |
|--------|-----------------|------|
| `data/raw/` | Raw data (CATH, PDB, DisProt, AlphaFold models), downloaded by scripts | Read-only, not committed |
| `data/processed/` | Data derived from raw data (domain structures, networks, per-residue tables) | Rebuilt by the workflow |
| `metadata/` | Data sources, checksums, selected domains and proteins | Committed |
| `scripts/` | Download, dataset selection, network, graphlet, evaluation and figure code | Committed |
| `config/` | All analysis settings (`config.yaml`) | Committed |
| `workflow/` | Snakemake `Snakefile` | Committed |
| `tools/` | ORCA (downloaded at a pinned commit and compiled by `scripts/setup_orca.py`) | Built by a script, not committed |
| `notebooks/` | Exploration, outputs cleared | Committed |
| `reports/` | Quarto report source and bibliography | Source committed, HTML/PDF not |
| `results/` | Everything the workflow produces | Rebuilt, not committed |
| `docs/` | This file, the reference method, the AI-use statement | Committed |
| `envs/` | Conda exports of the Pixi environment | Generated |
| `containers/` | `Dockerfile` and Apptainer recipe | Committed |
| `.github/workflows/` | The reproduce-from-a-clean-clone check | Committed |
