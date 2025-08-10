#!/usr/bin/env python3
import os, subprocess, sys, shutil
mode = sys.argv[1] if len(sys.argv) > 1 else "conda"  # conda | pip
def run(cmd):
    print(">>", " ".join(cmd)); subprocess.check_call(cmd)
if mode == "conda":
    if not shutil.which("conda"):
        print("Conda not found. Try: python install.py pip", file=sys.stderr); sys.exit(1)
    env = "bakeoff-fp"
    run(["conda", "create", "-y", "-n", env, "-c", "conda-forge",
         "python=3.10", "rdkit", "numpy", "pandas", "tqdm", "pubchempy"])
    print(f">> Done. Activate with: conda activate {env}")
    print(">> (Optional) In that env: pip install map4 mhfp")
elif mode == "pip":
    run([sys.executable, "-m", "venv", ".venv"])
    pip = ".venv/bin/pip" if os.name != "nt" else r".venv\Scripts\pip"
    run([pip, "install", "--upgrade", "pip"])
    run([pip, "install", "-r", "requirements.txt"])
    run([pip, "install", "rdkit-pypi"])
    print(">> Done. Activate your venv and run the scripts.")
else:
    print("Usage: python install.py [conda|pip]"); sys.exit(1)
