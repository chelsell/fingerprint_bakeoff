#!/usr/bin/env python3
# fingerprint_bakeoff.py — bakeoff runner with robust MAP4 + NMR-proxy + Sim1H/Sim13C + plugins
import argparse, os, sys, csv, math
import numpy as np, pandas as pd
from tqdm import tqdm

# RDKit
try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors as rdmol, rdmolops
    from rdkit.Chem.rdReducedGraphs import GetErGFingerprint
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception as e:
    print("RDKit is required.", file=sys.stderr); raise

# Geometry→NMR proxy (optional)
try:
    from nmr_proxy import nmrproxy_vector, zscore, cosine_from_dense
except Exception:
    def zscore(A):
        mu = A.mean(axis=0, keepdims=True); sd = A.std(axis=0, keepdims=True) + 1e-8
        return (A - mu) / sd
    def cosine_from_dense(X):
        X = X.astype(np.float32); n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return (X/n) @ (X/n).T
    def nmrproxy_vector(*a, **k): return None

# Simulated spectra backends (offline preferred)
try:
    from spectra_sim_offline import simulate_1h_vector as sim1h_off, simulate_13c_vector as sim13c_off
except Exception:
    sim1h_off = sim13c_off = None
try:
    from spectra_sim import simulate_1h_vector as sim1h_on, simulate_13c_vector as sim13c_on
except Exception:
    sim1h_on = sim13c_on = None

# Plugin loader
try:
    from nmr_plugins import load_plugins
except Exception:
    def load_plugins(_): 
        print("[plugin] loader not available; skipping plugins")
        return {}

DEFAULT_SMILES = {
    "Ketamine": "CNC1(CCCCC1=O)c2ccccc2Cl",
    "R-Norketamine": "NC1(CCCCC1=O)c2ccccc2Cl",
    "Esketamine": "CNC1(CCCCC1=O)c2ccccc2Cl",
    "Tiletamine": "CCN(C(=O)C1(NC)CCCCC1=O)C2=NC(Cl)=NC(Cl)=N2",
    "Dextromethorphan": "COc1ccc2c(c1)C[C@]34C=CCN(C3)C[C@@H]4Oc5ccc(OC)cc5",
}

# -------- similarity helpers --------
def to_bit_array(bv, nbits_hint=None):
    if hasattr(bv, "GetNumBits"):
        arr = np.zeros((bv.GetNumBits(),), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, arr); return arr
    if isinstance(bv, np.ndarray): return bv.astype(np.uint8, copy=False)
    if isinstance(bv, (list, tuple)): return np.asarray(bv, dtype=np.uint8)
    raise TypeError(f"Unsupported FP type: {type(bv)}")

def tanimoto_from_bits(A):
    A = A.astype(np.uint8); dot = A @ A.T; a = A.sum(axis=1)[:,None]
    denom = a + a.T - dot; denom[denom==0] = 1; return (dot/denom).astype(np.float32)

def tanimoto_from_counts(A):
    A = A.astype(np.float32); dot = A @ A.T; aa = (A*A).sum(axis=1)[:,None]
    denom = aa + aa.T - dot; denom[denom==0] = 1.0; return (dot/denom).astype(np.float32)

def jaccard_from_minhash(sig):
    return (sig[:,None,:] == sig[None,:,:]).mean(-1).astype(np.float32)

# -------- canonicalization & fingerprints --------
def molify(smi):
    m = Chem.MolFromSmiles(smi)
    if not m: return None
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
    if frags: m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    Chem.SanitizeMol(m); return m

def fp_morgan_bits(m, nbits, radius, chirality):
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits, useChirality=chirality)

def fp_morgan_counts(m, nbits, radius, chirality):
    hv = AllChem.GetHashedMorganFingerprint(m, radius, nBits=nbits, useChirality=chirality)
    dense = np.zeros((nbits,), dtype=np.uint16)
    for k, v in hv.GetNonzeroElements().items(): dense[k % nbits] = v
    return dense

def fp_morgan_features(m, nbits, radius, chirality):
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits, useFeatures=True, useChirality=chirality)

def fp_rdkit_path(m, nbits): return rdmolops.RDKFingerprint(m, fpSize=nbits, minPath=1, maxPath=7)
def fp_atompair(m, nbits):  return rdmol.GetHashedAtomPairFingerprintAsBitVect(m, nbits)
def fp_toptorsion(m, nbits):return rdmol.GetHashedTopologicalTorsionFingerprintAsBitVect(m, nbits)
def fp_maccs166(m):         return MACCSkeys.GenMACCSKeys(m)

def fp_erg(m):
    try: from rdkit.Chem.rdReducedGraphs import GetErGFingerprint; return GetErGFingerprint(m)
    except Exception: return None

def _normalize_map4_output(raw, nbits):
    import numpy as _np
    if isinstance(raw, _np.ndarray) and raw.ndim==1 and raw.size==nbits:
        return raw.astype(_np.float32, copy=False)
    try:
        if hasattr(raw, "__iter__") and len(raw)>0 and hasattr(raw[0], "__iter__"):
            idx, cnt = [], []
            for t in raw:
                if len(t)>=2:
                    i, c = int(t[0]), float(t[1]); idx.append(i); cnt.append(c)
            if idx:
                v = _np.zeros((nbits,), dtype=_np.float32)
                idx = _np.asarray(idx, dtype=_np.int64) % nbits; cnt = _np.asarray(cnt, dtype=_np.float32)
                _np.add.at(v, idx, cnt); return v
    except Exception: pass
    try:
        arr = _np.asarray(raw, dtype=_np.int64).ravel()
        if arr.size>0 and _np.all(_np.isfinite(arr)):
            v = _np.zeros((nbits,), dtype=_np.float32); v[arr % nbits] = 1.0; return v
    except Exception: pass
    return None

def fp_map4_bits(m, nbits):
    try:
        from map4 import MAP4Calculator
        calc = MAP4Calculator(dimensions=nbits)
        raw = calc.calculate(m)
        return _normalize_map4_output(raw, nbits)
    except Exception:
        return None

def fp_mhfp_sig(m, nbits, seed=42):
    try:
        from mhfp.encoder import MHFPEncoder
        enc = MHFPEncoder(nbits, seed=seed); return enc.EncodeMol(m)
    except Exception:
        return None

# -------- bakeoff driver --------
def run_bakeoff(df, outdir, queries, nbits=2048, radius=2, chirality=True,
                with_map4=True, with_mhfp=True,
                with_nmrproxy=False, nmr_confs=20, nmr_sim="ang",
                with_sim1h=False, with_sim13c=False,
                freq_1h=400.0, lw_1h=1.0, ppm1h=(0.0,10.0),
                freq_13c=100.0, lw_13c=2.0, ppm13c=(0.0,220.0),
                sim_bins=4096, write_mats=False,
                sim_offline=False, solvent="Chloroform-D1 (CDCl3)",
                with_plugins=False, plugins_dir="nmr_plugins",
                fuse_with=None, lambda_plugin=0.2):

    os.makedirs(outdir, exist_ok=True)

    names, mols, smiles = [], [], []
    for _, row in df.iterrows():
        m = molify(row["smiles"])
        if m is None: continue
        names.append(str(row["name"])); mols.append(m); smiles.append(row["smiles"])
    if not names: raise ValueError("No valid molecules parsed.")

    mats = {}

    # pick online/offline spectra funcs
    simulate_1h_vector  = sim1h_off  if sim_offline else sim1h_on
    simulate_13c_vector = sim13c_off if sim_offline else sim13c_on

    # classic FPs
    for tag, fn in [
        (f"MorganBits_r{radius}", lambda m: fp_morgan_bits(m, nbits, radius, chirality)),
        (f"MorganFeatBits_r{radius}", lambda m: fp_morgan_features(m, nbits, radius, chirality)),
        ("RDKitPath", lambda m: fp_rdkit_path(m, nbits)),
        ("AtomPair", lambda m: fp_atompair(m, nbits)),
        ("TopTorsion", lambda m: fp_toptorsion(m, nbits)),
    ]:
        rows = [to_bit_array(fn(m)) for m in tqdm(mols, desc=f"{tag} FPs")]
        mats[tag] = ("bits", np.vstack(rows))

    rows = [fp_morgan_counts(m, nbits, radius, chirality) for m in tqdm(mols, desc=f"MorganCounts_r{radius}")]
    mats[f"MorganCounts_r{radius}"] = ("counts", np.vstack(rows))

    rows = [to_bit_array(fp_maccs166(m)) for m in tqdm(mols, desc="MACCS166 FPs")]
    mats["MACCS166"] = ("bits", np.vstack(rows))

    rows, widths, is_binary = [], set(), True
    for m in tqdm(mols, desc="ErG FPs"):
        v = fp_erg(m)
        if v is None: rows=[]; break
        arr = np.asarray(v); rows.append(arr); widths.add(arr.size)
        if is_binary and np.max(arr)>1: is_binary=False
    if rows and len(widths)==1:
        X = np.vstack(rows); mats["ErG"] = ("bits" if is_binary else "counts", X.astype(np.float32))

    if with_map4:
        rows = []
        for m in tqdm(mols, desc="MAP4 FPs"):
            vec = fp_map4_bits(m, nbits)
            if vec is None: rows=[]; break
            rows.append(vec)
        if rows:
            X = np.vstack(rows).astype(np.float32)
            mats["MAP4"] = ("bits" if np.all((X==0.0)|(X==1.0)) else "counts", X)

    if with_mhfp:
        rows = []
        for m in tqdm(mols, desc="MHFP6 signatures"):
            sig = fp_mhfp_sig(m, nbits)
            if sig is None: rows=[]; break
            rows.append(sig)
        if rows:
            mats["MHFP6"] = ("minhash", np.vstack(rows))

    # Geometry→NMR proxy
    if with_nmrproxy:
        vecs, ok = [], True
        for m in tqdm(mols, desc=f"NMRProxy (confs={nmr_confs})"):
            v = nmrproxy_vector(m, n_conf=nmr_confs)
            if v is None: ok=False; break
            vecs.append(v.astype(np.float32))
        if ok and len(vecs)==len(mols):
            V = np.vstack(vecs); Vz = zscore(V)
            mats[f"NMRProxy[{nmr_sim}]"] = ("dense", Vz)
        else:
            print("[warn] NMRProxy failed; skipping.", flush=True)

    # Simulated 1H spectra
    if with_sim1h and simulate_1h_vector is not None:
        vecs, ok = [], True
        for smi in tqdm(smiles, desc=f"Sim1H ({'offline' if sim_offline else 'online'})"):
            v = simulate_1h_vector(smi, freq_mhz=freq_1h, lw_hz=lw_1h,
                                   ppm_min=ppm1h[0], ppm_max=ppm1h[1], npts=sim_bins, solvent=solvent)
            if v is None: ok=False; break
            vecs.append(v)
        if ok and len(vecs)==len(smiles):
            mats[f"Sim1H_{int(freq_1h)}MHz"] = ("dense", np.vstack(vecs))
        else:
            print("[warn] Sim1H failed for at least one molecule; skipping.", flush=True)

    # Simulated 13C spectra
    if with_sim13c and simulate_13c_vector is not None:
        vecs, ok = [], True
        for smi in tqdm(smiles, desc=f"Sim13C ({'offline' if sim_offline else 'online'})"):
            v = simulate_13c_vector(smi, freq_mhz=freq_13c, lw_hz=lw_13c,
                                    ppm_min=ppm13c[0], ppm_max=ppm13c[1], npts=sim_bins, solvent=solvent)
            if v is None: ok=False; break
            vecs.append(v)
        if ok and len(vecs)==len(smiles):
            mats[f"Sim13C_{int(freq_13c)}MHz"] = ("dense", np.vstack(vecs))
        else:
            print("[warn] Sim13C failed for at least one molecule; skipping.", flush=True)

    # ---------- NMR PLUGINS ----------
    if with_plugins:
        plugs = load_plugins(plugins_dir)
        for pname, plug in plugs.items():
            vecs = []
            ok = True
            for m in tqdm(mols, desc=f"PLUGIN:{pname} vectorize"):
                try:
                    v = plug.mod.compute_vector(m)
                except Exception as e:
                    print(f"[plugin:{pname}] compute_vector error: {e}")
                    ok = False; break
                if v is None:
                    ok = False; break
                vecs.append(np.asarray(v, dtype=np.float32))
            if not ok or not vecs:
                print(f"[plugin:{pname}] skipped (vectorization failed)."); 
                continue
            Xp = np.vstack(vecs)
            try:
                Sp = plug.mod.similarity_matrix(Xp).astype(np.float32)
            except Exception as e:
                print(f"[plugin:{pname}] similarity_matrix error: {e}")
                continue
            mats[f"PLUGIN:{pname}"] = ("precomp", Sp)

            # Optional fusion with base FP
            if fuse_with and fuse_with in mats:
                kind, Xbase = mats[fuse_with]
                if kind == "bits":     Sbase = tanimoto_from_bits(Xbase)
                elif kind == "counts": Sbase = tanimoto_from_counts(Xbase)
                elif kind == "minhash":Sbase = jaccard_from_minhash(Xbase)
                elif kind == "dense":  Sbase = cosine_from_dense(Xbase)
                elif kind == "precomp":Sbase = Xbase
                else: raise ValueError(f"unknown kind {kind}")
                Sfusion = (1.0 - float(lambda_plugin)) * Sbase + float(lambda_plugin) * Sp
                mats[f"FUSED({fuse_with}+{pname})"] = ("precomp", Sfusion)
            elif fuse_with:
                print(f"[plugin:{pname}] fuse base '{fuse_with}' not found; skipping fusion.")

    # similarities + leaderboard
    leader_rows = []
    for tag, (kind, X) in mats.items():
        if kind == "bits":      S = tanimoto_from_bits(X)
        elif kind == "counts":  S = tanimoto_from_counts(X)
        elif kind == "minhash": S = jaccard_from_minhash(X)
        elif kind == "dense":
            S = cosine_from_dense(X)
            if tag.startswith("NMRProxy["):
                mode = tag.split("[",1)[1].split("]",1)[0]
                if mode == "cos01": S = 0.5*(S + 1.0)
                elif mode == "ang": S = 1.0 - np.arccos(np.clip(S,-1.0,1.0))/math.pi
        elif kind == "precomp":
            S = X
        else:
            raise ValueError(f"unknown kind {kind}")

        if write_mats:
            pd.DataFrame(S, index=names, columns=names).to_csv(
                os.path.join(outdir, f"sim_{tag}.csv"), float_format="%.5f"
            )

        for q in queries:
            if q not in names: continue
            i = names.index(q); order = np.argsort(-S[i]); rank = 0
            for j in order:
                if j == i: continue
                rank += 1
                leader_rows.append({"fingerprint": tag, "query": q, "rank": rank,
                                    "neighbor": names[j], "score": float(S[i,j])})

    leaderboard = pd.DataFrame(leader_rows).sort_values(["query","fingerprint","rank"])
    leaderboard.to_csv(os.path.join(outdir, "leaderboard.csv"), index=False)
    print(f"[ok] wrote {os.path.join(outdir, 'leaderboard.csv')}")

# CSV loader + CLI
def read_input(path, name_col=None, smiles_col=None):
    if path is None:
        return pd.DataFrame({"name": list(DEFAULT_SMILES.keys()), "smiles": list(DEFAULT_SMILES.values())})
    with open(path, "r", newline="") as f: sample = f.read(4096)
    delim = "," if sample.count(",") >= sample.count("\t") else "\t"
    df = pd.read_csv(path, sep=delim, dtype=str, quoting=csv.QUOTE_MINIMAL)
    if name_col is None:
        for c in df.columns:
            if c.lower() in ("name","compound","id","chembl_id","label"): name_col = c; break
    if smiles_col is None:
        for c in df.columns:
            if c.lower() in ("smiles","canonical_smiles","can_smiles"): smiles_col = c; break
    if name_col is None or smiles_col is None:
        raise ValueError("Specify --name-col and --smiles-col.")
    df = df.rename(columns={name_col: "name", smiles_col: "smiles"})
    return df[["name","smiles"]].dropna()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--name-col", dest="name_col", default=None)
    ap.add_argument("--smiles-col", dest="smiles_col", default=None)
    ap.add_argument("--outdir", default="bakeoff_results")
    ap.add_argument("--queries", nargs="*", default=["Ketamine","R-Norketamine"])
    ap.add_argument("--nbits", type=int, default=2048)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--no-chirality", action="store_true")
    ap.add_argument("--with-map4", action="store_true")
    ap.add_argument("--with-mhfp", action="store_true")
    ap.add_argument("--with-nmrproxy", action="store_true")
    ap.add_argument("--nmr-confs", type=int, default=20)
    ap.add_argument("--nmr-sim", choices=["cos","cos01","ang"], default="ang")
    # Simulated spectra options
    ap.add_argument("--with-sim1h", action="store_true")
    ap.add_argument("--with-sim13c", action="store_true")
    ap.add_argument("--freq-1h", type=float, default=400.0)
    ap.add_argument("--lw-1h", type=float, default=1.0)
    ap.add_argument("--ppm-1h", type=str, default="0,10")
    ap.add_argument("--freq-13c", type=float, default=100.0)
    ap.add_argument("--lw-13c", type=float, default=2.0)
    ap.add_argument("--ppm-13c", type=str, default="0,220")
    ap.add_argument("--sim-bins", type=int, default=4096)
    ap.add_argument("--write-mats", action="store_true")
    ap.add_argument("--sim-offline", action="store_true",
                    help="Use NMRShiftDB2 Java predictors (no internet). Set SHIFTDB_LIB to the JAR folder.")
    ap.add_argument("--solvent", type=str, default="Chloroform-D1 (CDCl3)")
    # Plugin + fusion flags
    ap.add_argument("--with-plugins", action="store_true",
                    help="Discover and run plugins from --plugins-dir.")
    ap.add_argument("--plugins-dir", default="nmr_plugins")
    ap.add_argument("--fuse-with", default=None,
                    help="Fuse a base FP tag (e.g., MorganCounts_r2) with plugin sims.")
    ap.add_argument("--lambda-plugin", type=float, default=0.2,
                    help="λ for fusion: S = (1−λ)S_base + λS_plugin")

    args = ap.parse_args()
    ppm1h = tuple(float(x) for x in args.ppm_1h.split(","))
    ppm13c = tuple(float(x) for x in args.ppm_13c.split(","))
    df = read_input(args.inp, args.name_col, args.smiles_col)
    run_bakeoff(
        df, args.outdir, args.queries,
        nbits=args.nbits, radius=args.radius, chirality=(not args.no_chirality),
        with_map4=args.with_map4, with_mhfp=args.with_mhfp,
        with_nmrproxy=args.with_nmrproxy, nmr_confs=args.nmr_confs, nmr_sim=args.nmr_sim,
        with_sim1h=args.with_sim1h, with_sim13c=args.with_sim13c,
        freq_1h=args.freq_1h, lw_1h=args.lw_1h, ppm1h=ppm1h,
        freq_13c=args.freq_13c, lw_13c=args.lw_13c, ppm13c=ppm13c,
        sim_bins=args.sim_bins, write_mats=args.write_mats,
        sim_offline=args.sim_offline, solvent=args.solvent,
        with_plugins=args.with_plugins, plugins_dir=args.plugins_dir,
        fuse_with=args.fuse_with, lambda_plugin=args.lambda_plugin,
    )

if __name__ == "__main__":
    main()

