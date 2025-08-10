#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-conda}"   # conda | pip

if [[ "$MODE" == "conda" ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    echo "Conda not found. Try: bash install.sh pip" >&2
    exit 1
  fi
  ENV="bakeoff-fp"
  echo ">> Creating env: $ENV (conda-forge)"
  conda create -y -n "$ENV" -c conda-forge python=3.10 rdkit numpy pandas tqdm pubchempy
  echo ">> Activate with: conda activate $ENV"
  echo ">> Installing optional extras (MAP4 fork + MHFP)"
  conda run -n "$ENV" python -m pip install --upgrade pip
  conda run -n "$ENV" python -m pip install map4-ojmb==1.0 mhfp
  echo ">> Done."
elif [[ "$MODE" == "pip" ]]; then
  echo ">> Creating venv .venv and installing requirements (+ rdkit-pypi)"
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  echo ">> Done. Activate with: source .venv/bin/activate"
else
  echo "Usage: bash install.sh [conda|pip]" >&2
  exit 1
fi
