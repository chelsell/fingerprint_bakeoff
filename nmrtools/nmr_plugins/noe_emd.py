# nmr_plugins/noe_emd.py
# Contact-NOE histogram (r^-6) with Earth-Mover distance (1D Wasserstein per topopath).
# Similarity = exp(-EMD/σ), averaged over topological path slices.

import math, numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

NAME = "NOE_EMD_v2"
D_BINS = np.arange(2.0, 5.25, 0.25, dtype=float)  # [2.0..5.0] Å, step 0.25 -> 13 bins
TOPO_PATHS = (2, 3, 4, 5)
SIGMA = 0.35
VECTOR_SIZE = len(D_BINS) * len(TOPO_PATHS)

R_gas = 0.0019872041  # kcal/mol/K
KBT_298 = R_gas * 298.15

def _embed_minimize(mol, n_conf=25, seed=13, maxIts=400):
    p = AllChem.ETKDGv3(); p.randomSeed = seed; p.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=p))
    energies = []
    try:
        mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        use_mmff = mp is not None
    except Exception:
        use_mmff = False
    for cid in cids:
        try:
            ff = (AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
                  if use_mmff else AllChem.UFFGetMoleculeForceField(mol, confId=cid))
            ff.Minimize(maxIts=maxIts)
            e = ff.CalcEnergy()
        except Exception:
            e = np.inf
        energies.append(e)
    keep = [cid for cid, e in zip(cids, energies) if np.isfinite(e)]
    E = np.array([e for e in energies if np.isfinite(e)], dtype=float)
    if E.size == 0:
        return [], np.array([])
    # prune ΔE ≤ 3kT to sharpen ensemble
    Emin = E.min()
    mask = (E - Emin) <= (3.0 * KBT_298)
    keep = [cid for cid, ok in zip(keep, mask) if ok]
    E = E[mask]
    return keep, E

def _h_indices_parents(mol):
    H = []
    parent = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 1:
            idx = a.GetIdx()
            H.append(idx)
            parent[idx] = a.GetNeighbors()[0].GetIdx()
    return H, parent

def _hist_for_conf(mol, cid):
    conf = mol.GetConformer(cid)
    H, parent = _h_indices_parents(mol)
    topo = Chem.GetDistanceMatrix(mol)
    nbins = len(D_BINS); npaths = len(TOPO_PATHS)
    hist = np.zeros((npaths, nbins), dtype=float)
    for i, hi in enumerate(H):
        ri = conf.GetAtomPosition(hi)
        for hj in H[i+1:]:
            rj = conf.GetAtomPosition(hj)
            pi, pj = parent[hi], parent[hj]
            path = int(topo[pi, pj])
            if path not in TOPO_PATHS:
                continue
            dx = ri.x - rj.x; dy = ri.y - rj.y; dz = ri.z - rj.z
            d = math.sqrt(dx*dx + dy*dy + dz*dz)
            if d < D_BINS[0] or d > D_BINS[-1]:
                continue
            w = d ** -6.0
            bi = int(np.searchsorted(D_BINS, d, side="left"))
            hist[TOPO_PATHS.index(path), bi] += w
    # normalize per path slice
    for r in range(hist.shape[0]):
        s = hist[r].sum()
        if s > 0:
            hist[r] /= s
    return hist

def _wasserstein_1d(p, q, widths):
    cume = 0.0; cost = 0.0
    for i in range(len(p)):
        cume += (p[i] - q[i])
        cost += abs(cume) * widths[i]
    return cost

def compute_vector(mol, n_conf=25, seed=13):
    m = Chem.AddHs(mol)
    keep, E = _embed_minimize(m, n_conf=n_conf, seed=seed)
    if not keep:
        return None
    E = E - E.min()
    w = np.exp(-E / KBT_298); w /= w.sum()
    Htot = np.zeros((len(TOPO_PATHS), len(D_BINS)), dtype=float)
    for wi, cid in zip(w, keep):
        Htot += wi * _hist_for_conf(m, cid)
    return Htot.flatten().astype(np.float32)

def similarity_matrix(X: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    """X shape: (N, D) with D == len(TOPO_PATHS)*len(D_BINS)."""
    n, D = X.shape
    nb = len(D_BINS); npth = len(TOPO_PATHS)
    expected = nb * npth
    if D != expected:
        raise ValueError(f"expected vector length {expected} (paths={npth} × bins={nb}), got {D}")
    widths = np.diff(np.r_[D_BINS, D_BINS[-1]])
    widths[-1] = widths[-2] if nb > 1 else 1.0

    mats = X.reshape(n, npth, nb)
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        S[i, i] = 1.0
        Hi = mats[i]
        for j in range(i+1, n):
            Hj = mats[j]
            emd = 0.0
            for r in range(npth):
                emd += _wasserstein_1d(Hi[r], Hj[r], widths)
            emd /= npth
            s = math.exp(-emd / float(sigma))
            S[i, j] = S[j, i] = s
    return S

