# 🟢 Safe to skim
# nmr_proxy.py — geometry→NMR proxy vector for small molecules
import math, numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

R_gas = 0.0019872041  # kcal/mol/K

def _sanitize_and_addHs(m):
    if m is None: return None
    try:
        return Chem.AddHs(m)
    except Exception:
        return None

def _embed_minimize(mol, n_conf=20, seed=13, maxIts=400):
    params = AllChem.ETKDGv3(); params.randomSeed = seed; params.numThreads = 0
    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params))
    energies = []
    try:
        mp = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94')
        use_mmff = mp is not None
    except Exception:
        use_mmff = False
    for cid in conf_ids:
        try:
            ff = (AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
                  if use_mmff else AllChem.UFFGetMoleculeForceField(mol, confId=cid))
            ff.Minimize(maxIts=maxIts)
            e = ff.CalcEnergy()
        except Exception:
            e = np.inf
        energies.append(e)
    keep = [cid for cid, e in zip(conf_ids, energies) if np.isfinite(e)]
    E = np.array([e for e in energies if np.isfinite(e)], dtype=float)
    return keep, E

def _boltz_weights(energies, T=298.15):
    if len(energies) == 0: return np.array([])
    E = energies - energies.min()
    w = np.exp(-E / (R_gas*T)); w /= w.sum()
    return w

def _heavy_parent(mol):
    parents = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == 'H':
            parents[a.GetIdx()] = a.GetNeighbors()[0].GetIdx()
    return parents

def _aromatic_rings(mol, confId):
    ri = mol.GetRingInfo(); conf = mol.GetConformer(confId); out = []
    for ring in ri.BondRings():
        atoms = list({mol.GetBondWithIdx(b).GetBeginAtomIdx() for b in ring} |
                     {mol.GetBondWithIdx(b).GetEndAtomIdx() for b in ring})
        if not all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in atoms):
            continue
        coords = np.array([conf.GetAtomPosition(i) for i in atoms], dtype=float)
        centroid = coords.mean(0)
        X = coords - centroid
        _, _, vh = np.linalg.svd(X, full_matrices=False)
        normal = vh[-1] / np.linalg.norm(vh[-1])
        out.append((centroid, normal))
    return out

def _ring_current_proxy(mol, confId, k=1.0, dmin=0.5):
    conf = mol.GetConformer(confId)
    rings = _aromatic_rings(mol, confId)
    if not rings: return 0.0
    vals = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'H': continue
        rH = np.array(conf.GetAtomPosition(a.GetIdx()), dtype=float)
        s = 0.0
        for c, n in rings:
            v = rH - c
            d = np.linalg.norm(v)
            if d < dmin: continue
            u = v / d
            cos_th = abs(np.dot(u, n))
            s += k * (1.0 - 3.0*(cos_th**2)) / (d**3)
        vals.append(s)
    return float(np.mean(vals)) if vals else 0.0

def _NOE_r6_hist(mol, confId, bins=(2.5,3.0,3.5,4.0,5.0), topopath=(2,5)):
    conf = mol.GetConformer(confId)
    H = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol()=='H']
    parents = _heavy_parent(mol)
    dm = Chem.GetDistanceMatrix(mol)  # topological distances
    dists = []
    for i, hi in enumerate(H):
        for hj in H[i+1:]:
            ri = np.array(conf.GetAtomPosition(hi)); rj = np.array(conf.GetAtomPosition(hj))
            d = np.linalg.norm(ri-rj)
            pi, pj = parents[hi], parents[hj]
            topo = dm[pi, pj]
            if topopath[0] <= topo <= topopath[1] and d <= bins[-1]:
                dists.append(d)
    if not dists:
        return np.zeros(len(bins), dtype=float)
    dists = np.asarray(dists); weights = dists**-6
    hist = np.zeros(len(bins), dtype=float)
    for d, w in zip(dists, weights):
        idx = np.searchsorted(bins, d, side='left')
        if idx < len(hist): hist[idx] += w
    s = hist.sum()
    return hist/s if s > 0 else hist

def _karplus_J(phi_deg, A=7.8, B=-1.2, C=0.3):
    phi = phi_deg * math.pi / 180.0
    return A*(math.cos(phi)**2) + B*math.cos(phi) + C

def _vicinal_J_summary(mol, confId):
    conf = mol.GetConformer(confId)
    Js = []
    for b in mol.GetBonds():
        x, y = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        Hx = [n.GetIdx() for n in mol.GetAtomWithIdx(x).GetNeighbors() if n.GetAtomicNum()==1]
        Hy = [n.GetIdx() for n in mol.GetAtomWithIdx(y).GetNeighbors() if n.GetAtomicNum()==1]
        for hx in Hx:
            for hy in Hy:
                phi = rdMolTransforms.GetDihedralDeg(conf, hx, x, y, hy)
                Js.append(_karplus_J(phi))
    if not Js: return 0.0, 0.0, 0
    arr = np.asarray(Js, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) if arr.size>1 else 0.0), int(arr.size)

def nmrproxy_vector(mol, n_conf=20, T=298.15, noe_bins=(2.5,3.0,3.5,4.0,5.0)):
    """Return dense vector: [NOE hist..., J_mean, ring_proxy] or None on failure."""
    mh = _sanitize_and_addHs(mol)
    if mh is None: return None
    confs, E = _embed_minimize(mh, n_conf=n_conf)
    if not confs: return None
    w = _boltz_weights(E, T=T)
    noe = np.zeros(len(noe_bins), dtype=float)
    rc, Jm = [], []
    for idx, cid in enumerate(confs):
        noe += w[idx] * _NOE_r6_hist(mh, cid, bins=noe_bins)
        rc.append(_ring_current_proxy(mh, cid))
        j_mean, _, _ = _vicinal_J_summary(mh, cid)
        Jm.append(j_mean)
    return np.hstack([noe, np.array([np.dot(w, np.array(Jm)), np.dot(w, np.array(rc))], dtype=float)])

def zscore(A):
    mu = A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True) + 1e-8
    return (A - mu) / sd

def cosine_from_dense(X):
    X = X.astype(np.float32, copy=False)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms
    return (Xn @ Xn.T).astype(np.float32)

