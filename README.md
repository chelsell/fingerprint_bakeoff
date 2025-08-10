# Fingerprint Bake‑off (IsoBind helper)

Compare multiple molecular fingerprints on confusable drug families (5×5 sets).
Supports: Morgan (bits/counts), RDKit Path/AtomPair/Topological Torsion, MACCS166, ErG (bits/counts), MAP4, MHFP6.

## Quick start

### Conda (recommended)
```bash
conda create -y -n bakeoff-fp -c conda-forge python=3.10 rdkit numpy pandas tqdm pubchempy
conda activate bakeoff-fp
python -m pip install --upgrade pip
# Optional extras
python -m pip install map4-ojmb==1.0 mhfp
```
Run groups:
```bash
python run_groups.py --outdir runs --with-map4 --with-mhfp --write-mats
```

### Pip + venv (Linux wheels)
```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python fingerprint_bakeoff.py --outdir results
```

## Troubleshooting
- **GLIBCXX errors**: `conda install -y -c conda-forge "libstdcxx-ng>=12" "libgcc-ng>=12"` and `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`.
- **MAP4 import**: `python -m pip install map4-ojmb==1.0` (no `tmap`); or use a Python 3.8 env with `tmap` + `map4@v1.0`.
- **Variable-length MAP4 features**: engine folds to fixed-length bits automatically (you'll see an `[info]` line).
- **No rows for MAP4/MHFP**: engine now prints `[warn]` with first failure and still includes partial encodes.

## Outputs
Per group: `leaderboard.csv`; optional `sim_<FP>.csv` (with aligned labels).
# fingerprint_bakeoff
