#!/usr/bin/env python3
import argparse, os, sys, csv
import numpy as np, pandas as pd
from tqdm import tqdm
from importlib.util import find_spec

# --- RDKit ---
try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, MACCSkeys, rdMolDescriptors as rdmol, rdmolops
    from rdkit.Chem.rdReducedGraphs import GetErGFingerprint
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception as e:
    print("RDKit is required. Use install.sh or install.py to set it up.", file=sys.stderr)
    raise

# --- Defaults (tiny sanity set) ---
DEFAULT_SMILES = {
    "Ketamine": "CNC1(CCCCC1=O)c2ccccc2Cl",
    "R-Norketamine": "NC1(CCCCC1=O)c2ccccc2Cl",
    "Esketamine": "CNC1(CCCCC1=O)c2ccccc2Cl",
    "Tiletamine": "CCN(C(=O)C1(NC)CCCCC1=O)C2=NC(Cl)=NC(Cl)=N2",
    "Dextromethorphan": "COc1ccc2c(c1)C[C@]34C=CCN(C3)C[C@@H]4Oc5ccc(OC)cc5",
}

# --- Helpers ---
def to_bit_array(bv):
    """ExplicitBitVect -> np.uint8[nbits]; np.ndarray passthrough."""
    if hasattr(bv, "GetNumBits"):
        arr = np.zeros((bv.GetNumBits(),), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, arr)
        return arr
    if isinstance(bv, np.ndarray):
        return bv.astype(np.uint8, copy=False)
    if isinstance(bv, (list, tuple)):
        return np.asarray(bv, dtype=np.uint8)
    raise TypeError(f"Unsupported FP type: {type(bv)}")

def tanimoto_from_bits(A):
    A = A.astype(np.uint8)
    dot = A @ A.T
    a = A.sum(axis=1)[:, None]
    denom = a + a.T - dot
    denom[denom == 0] = 1
    return (dot / denom).astype(np.float32)

def tanimoto_from_counts(A):
    A = A.astype(np.float32)
    dot = A @ A.T
    aa = (A * A).sum(axis=1)[:, None]
    denom = aa + aa.T - dot
    denom[denom == 0] = 1.0
    return (dot / denom).astype(np.float32)

def jaccard_from_minhash(sig):
    """Approx Jaccard from equalities of MinHash signatures (uint32)."""
    return (sig[:, None, :] == sig[None, :, :]).mean(-1).astype(np.float32)

def molify(smi):
    m = Chem.MolFromSmiles(smi)
    if not m:
        return None
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
    if frags:
        m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    Chem.SanitizeMol(m)
    return m

# --- FP functions ---
def fp_morgan_bits(m, nbits, radius, chirality):
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits, useChirality=chirality)

def fp_morgan_counts(m, nbits, radius, chirality):
    hv = AllChem.GetHashedMorganFingerprint(m, radius, nBits=nbits, useChirality=chirality)
    dense = np.zeros((nbits,), dtype=np.uint16)
    for k, v in hv.GetNonzeroElements().items():
        dense[k % nbits] = v
    return dense

def fp_morgan_features(m, nbits, radius, chirality):
    return AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits, useFeatures=True, useChirality=chirality)

def fp_rdkit_path(m, nbits):
    return rdmolops.RDKFingerprint(m, fpSize=nbits, minPath=1, maxPath=7)

def fp_atompair(m, nbits):
    return rdmol.GetHashedAtomPairFingerprintAsBitVect(m, nbits)

def fp_toptorsion(m, nbits):
    return rdmol.GetHashedTopologicalTorsionFingerprintAsBitVect(m, nbits)

def fp_maccs166(m):
    return MACCSkeys.GenMACCSKeys(m)

def fp_erg(m):
    try:
        return GetErGFingerprint(m)
    except Exception:
        return None

def fp_mhfp_sig(m, nbits, seed=42):
    try:
        from mhfp.encoder import MHFPEncoder
        enc = MHFPEncoder(nbits, seed=seed)
        return enc.EncodeMol(m)
    except Exception:
        return None

# --- Main ---
def run_bakeoff(
    df,
    outdir,
    queries,
    nbits=2048,
    radius=2,
    chirality=True,
    with_map4=False,
    with_mhfp=False,
    write_mats=False,
):
    os.makedirs(outdir, exist_ok=True)

    # Parse molecules
    names, mols = [], []
    for _, row in df.iterrows():
        m = molify(row["smiles"])
        if m is None:
            continue
        names.append(str(row["name"]))
        mols.append(m)
    if not names:
        raise ValueError("No valid molecules parsed.")

    full_idx = np.arange(len(names))
    mats = {}  # tag -> (kind, X, idxs, local_names)

    # --- Standard FPs (always full coverage) ---
    for tag, fn in [
        (f"MorganBits_r{radius}", lambda m: fp_morgan_bits(m, nbits, radius, chirality)),
        (f"MorganFeatBits_r{radius}", lambda m: fp_morgan_features(m, nbits, radius, chirality)),
        ("RDKitPath", lambda m: fp_rdkit_path(m, nbits)),
        ("AtomPair", lambda m: fp_atompair(m, nbits)),
        ("TopTorsion", lambda m: fp_toptorsion(m, nbits)),
    ]:
        rows = [to_bit_array(fn(m)) for m in tqdm(mols, desc=f"{tag} FPs")]
        X = np.vstack(rows)
        mats[tag] = ("bits", X, full_idx, names)

    # Morgan counts
    rows = [fp_morgan_counts(m, nbits, radius, chirality) for m in tqdm(mols, desc=f"MorganCounts_r{radius}")]
    mats[f"MorganCounts_r{radius}"] = ("counts", np.vstack(rows), full_idx, names)

    # MACCS
    rows = [to_bit_array(fp_maccs166(m)) for m in tqdm(mols, desc="MACCS166 FPs")]
    mats["MACCS166"] = ("bits", np.vstack(rows), full_idx, names)

    # --- ErG (detect binary vs counts) ---
    rows, widths = [], set()
    is_binary = True
    for m in tqdm(mols, desc="ErG FPs"):
        v = fp_erg(m)
        if v is None:
            rows = []
            break
        arr = np.asarray(v)
        rows.append(arr)
        widths.add(arr.size)
        if is_binary and np.max(arr) > 1:
            is_binary = False
    if rows and len(widths) == 1:
        X = np.vstack(rows)
        kind = "bits" if is_binary else "counts"
        mats["ErG"] = (kind, X.astype(np.uint8 if is_binary else np.float32), full_idx, names)

    # --- MAP4 (robust; supports map4 and map4.map4; allows partial encodes) ---
    if with_map4 and find_spec("map4") is None:
        print("[warn] --with-map4 requested but 'map4' is not installed; skipping.")
        with_map4 = False

    calc = None
    if with_map4:
        try:
            try:
                from map4 import MAP4Calculator  # authors' package
            except ImportError:
                from map4.map4 import MAP4Calculator  # fork fallback
            calc = MAP4Calculator(dimensions=nbits)
        except Exception as e:
            print(f"[warn] MAP4 init failed: {e!r}")
            calc = None

    if calc is not None:
        feats, keep_idx, keep_names, bad = [], [], [], []
        for i, (nm, m) in enumerate(tqdm(list(zip(names, mols)), desc="MAP4 encode")):
            try:
                arr = np.asarray(calc.calculate(m))
                if arr is None or arr.size == 0:
                    raise ValueError("empty signature/features")
                feats.append(arr)
                keep_idx.append(i)
                keep_names.append(nm)
            except Exception as e:
                bad.append((nm, repr(e)))

        if not feats:
            print("[warn] Skipping MAP4: no encodes succeeded.")
        else:
            sizes = {f.size for f in feats}
            if len(sizes) == 1:
                # fixed-length signature -> treat as MinHash
                X = np.vstack([f.astype(np.uint32, copy=False) for f in feats])
                mats["MAP4"] = ("minhash", X, np.array(keep_idx), keep_names)
                L = next(iter(sizes))
                if L != nbits:
                    print(f"[info] MAP4 produced uniform length {L} (requested {nbits}); using {L}-length MinHash.")
            else:
                # variable-length features -> fold to nbits-bit vectors
                B = np.zeros((len(feats), nbits), dtype=np.uint8)
                for i, f in enumerate(feats):
                    idx = np.mod(f.astype(np.int64, copy=False), nbits)
                    B[i, idx] = 1
                mats["MAP4"] = ("bits", B, np.array(keep_idx), keep_names)
                lo, hi = min(sizes), max(sizes)
                print(f"[info] MAP4 returned variable-length features ({lo}..{hi}); folded to {nbits}-bit vectors.")
            if bad:
                first = f"{bad[0][0]}: {bad[0][1]}"
                print(f"[warn] MAP4 had {len(bad)}/{len(names)} encode failures (e.g., {first})")

# --- MHFP6 (robust; allows partial encodes) ---
    enc = None
    if with_mhfp and find_spec("mhfp") is None:
        print("[warn] --with-mhfp requested but 'mhfp' is not installed; skipping.")
        with_mhfp = False
    if with_mhfp:
        try:
            from mhfp.encoder import MHFPEncoder
            enc = MHFPEncoder(nbits, seed=42)
        except Exception as e:
            print(f"[warn] MHFP init failed: {e!r}")
            enc = None

    if enc is not None:
        rows, keep_idx, keep_names, bad = [], [], [], []
        for i, (nm, m) in enumerate(tqdm(list(zip(names, mols)), desc="MHFP6 signatures")):
            try:
                arr = np.asarray(enc.EncodeMol(m))  # <-- convert list -> ndarray
                if arr is None or arr.size == 0:
                    raise ValueError("empty signature")
                rows.append(arr.astype(np.uint32, copy=False))
                keep_idx.append(i)
                keep_names.append(nm)
            except Exception as e:
                bad.append((nm, repr(e)))
        if rows:
            mats["MHFP6"] = ("minhash", np.vstack(rows), np.array(keep_idx), keep_names)
            if bad:
                first = f"{bad[0][0]}: {bad[0][1]}"
                print(f"[warn] MHFP6 had {len(bad)}/{len(names)} encode failures (e.g., {first})")
        else:
            print("[warn] Skipping MHFP6: no encodes succeeded.")

    # --- Similarities, matrices, and leaderboard ---
    leader_rows = []
    for tag, (kind, X, idxs, local_names) in mats.items():
        if kind == "bits":
            S = tanimoto_from_bits(X)
        elif kind == "counts":
            S = tanimoto_from_counts(X)
        else:
            S = jaccard_from_minhash(X)

        if write_mats:
            pd.DataFrame(S, index=local_names, columns=local_names).to_csv(
                os.path.join(outdir, f"sim_{tag}.csv"), float_format="%.5f"
            )

        name_to_loc = {nm: j for j, nm in enumerate(local_names)}
        for q in queries:
            if q not in name_to_loc:
                continue  # this FP didn't encode that query
            i = name_to_loc[q]
            order = np.argsort(-S[i])
            rank = 0
            for j in order:
                if j == i:
                    continue
                rank += 1
                leader_rows.append(
                    {
                        "fingerprint": tag,
                        "query": q,
                        "rank": rank,
                        "neighbor": local_names[j],
                        "score": float(S[i, j]),
                    }
                )

    leaderboard = pd.DataFrame(leader_rows).sort_values(["query", "fingerprint", "rank"])
    leaderboard.to_csv(os.path.join(outdir, "leaderboard.csv"), index=False)
    print(f"[ok] wrote {os.path.join(outdir, 'leaderboard.csv')}")

# --- I/O ---
def read_input(path, name_col=None, smiles_col=None):
    if path is None:
        return pd.DataFrame({"name": list(DEFAULT_SMILES.keys()), "smiles": list(DEFAULT_SMILES.values())})
    with open(path, "r", newline="") as f:
        sample = f.read(4096)
    delim = "," if sample.count(",") >= sample.count("\t") else "\t"
    df = pd.read_csv(path, sep=delim, dtype=str, quoting=csv.QUOTE_MINIMAL)
    if name_col is None:
        for c in df.columns:
            if c.lower() in ("name", "compound", "id", "chembl_id", "label"):
                name_col = c
                break
    if smiles_col is None:
        for c in df.columns:
            if c.lower() in ("smiles", "canonical_smiles", "can_smiles"):
                smiles_col = c
                break
    if name_col is None or smiles_col is None:
        raise ValueError("Specify --name-col and --smiles-col.")
    df = df.rename(columns={name_col: "name", smiles_col: "smiles"})
    return df[["name", "smiles"]].dropna()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--name-col", dest="name_col", default=None)
    ap.add_argument("--smiles-col", dest="smiles_col", default=None)
    ap.add_argument("--outdir", default="bakeoff_results")
    ap.add_argument("--queries", nargs="*", default=["Ketamine", "R-Norketamine"])
    ap.add_argument("--nbits", type=int, default=2048)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--no-chirality", action="store_true")
    ap.add_argument("--with-map4", action="store_true")
    ap.add_argument("--with-mhfp", action="store_true")
    ap.add_argument("--write-mats", action="store_true")
    args = ap.parse_args()

    df = read_input(args.inp, args.name_col, args.smiles_col)
    run_bakeoff(
        df,
        args.outdir,
        args.queries,
        nbits=args.nbits,
        radius=args.radius,
        chirality=(not args.no_chirality),
        with_map4=args.with_map4,
        with_mhfp=args.with_mhfp,
        write_mats=args.write_mats,
    )

if __name__ == "__main__":
    main()

