# spectra_sim_offline.py — offline 1H/13C predicted spectra via NMRShiftDB2 predictor JARs
# Requires: Java (>=8), predictorh.jar / predictorc.jar + CDK libs in a folder
# Usage env: set SHIFTDB_LIB=/path/to/jars (folder containing predictor*.jar and CDK deps)
import os, re, math, tempfile, subprocess, shutil
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

DEF_SOLVENT = 'Chloroform-D1 (CDCl3)'

def _libdir():
    return os.environ.get("SHIFTDB_LIB", os.path.abspath("./nmrshiftdb_lib"))

def _ensure_molfile(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    if not m: return None
    m = Chem.AddHs(m)  # Test class adds H anyway; explicit H is fine
    try:
        AllChem.Compute2DCoords(m)
    except Exception:
        pass
    molblock = Chem.MolToMolBlock(m)
    fd, path = tempfile.mkstemp(suffix=".mol", prefix="shiftdb_")
    os.close(fd)
    with open(path, "w") as f:
        f.write(molblock)
    return path

def _class_path(libdir: str) -> str:
    # Include everything in libdir (predictor*.jar + deps). Java expands wildcards.
    wildcard = os.path.join(libdir, "*")
    # Classpath separator is ':' on *nix, ';' on Windows
    sep = os.pathsep
    return sep.join([wildcard])

_line_re = re.compile(r"^\s*\d+:\s*([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)\s+([-+]?\d+(?:\.\d+)?)")

def _predict_means(smiles: str, nucleus: str, solvent: str = DEF_SOLVENT, no3d: bool = True) -> list[float] | None:
    libdir = _libdir()
    if not os.path.isdir(libdir):
        print(f"[shiftdb] lib dir not found: {libdir}")
        return None
    molpath = _ensure_molfile(smiles)
    if molpath is None:
        return None
    try:
        # Class “Test” lives inside predictor*.jar
        cp = _class_path(libdir)
        main = "Test"
        args = ["java", "-Xmx1g", "-cp", cp, main, molpath, solvent]
        if no3d:
            args.append("no3d")
        # Use predictorh.jar for 1H, predictorc.jar for 13C; both should be in libdir
        # Java will find the appropriate classes on classpath (wildcard).
        out = subprocess.check_output(args, stderr=subprocess.STDOUT, text=True)
    except subprocess.CalledProcessError as e:
        print("[shiftdb] predictor failed:", e.output.strip())
        return None
    finally:
        try: os.remove(molpath)
        except Exception: pass

    # Parse lines like: "  3:   12.34   23.45   34.56" -> min mean max
    means = []
    for line in out.splitlines():
        m = _line_re.match(line)
        if m:
            _mn, mean, _mx = float(m.group(1)), float(m.group(2)), float(m.group(3))
            means.append(mean)
    if not means:
        # Some builds label columns differently; fallback: extract all floats per line
        for line in out.splitlines():
            toks = re.findall(r"[-+]?\d+(?:\.\d+)?", line)
            if len(toks) >= 4 and line.strip().startswith(tuple(str(i) for i in range(1,10))):
                means.append(float(toks[2]))
    return means or None

def _lorentzian(x, x0, fwhm):
    g = fwhm
    return (0.5*g) / (math.pi * ((x - x0)**2 + (0.5*g)**2))

def simulate_1h_vector(smiles, freq_mhz=400.0, lw_hz=1.0, ppm_min=0.0, ppm_max=10.0, npts=4096, solvent: str = DEF_SOLVENT):
    shifts = _predict_means(smiles, nucleus="H", solvent=solvent, no3d=True)
    if not shifts:
        return None
    x = np.linspace(ppm_min, ppm_max, npts, dtype=np.float32)
    y = np.zeros_like(x)
    fwhm_ppm = float(lw_hz) / float(freq_mhz)
    # No Js offline → stick + Lorentzian for each proton (unit integral)
    for ppm in shifts:
        y += _lorentzian(x, float(ppm), fwhm_ppm)
    nrm = np.linalg.norm(y) + 1e-12
    return (y / nrm).astype(np.float32)

def simulate_13c_vector(smiles, freq_mhz=100.0, lw_hz=2.0, ppm_min=0.0, ppm_max=220.0, npts=4096, solvent: str = DEF_SOLVENT):
    shifts = _predict_means(smiles, nucleus="C", solvent=solvent, no3d=True)
    if not shifts:
        return None
    x = np.linspace(ppm_min, ppm_max, npts, dtype=np.float32)
    y = np.zeros_like(x)
    fwhm_ppm = float(lw_hz) / float(freq_mhz)
    for ppm in shifts:
        y += _lorentzian(x, float(ppm), fwhm_ppm)
    nrm = np.linalg.norm(y) + 1e-12
    return (y / nrm).astype(np.float32)

