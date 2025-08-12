# nmr_plugins/template_nmr.py
import numpy as np
from rdkit import Chem

NAME = "MyNMR"
VECTOR_SIZE = 128  # optional hint

def compute_vector(mol) -> np.ndarray | None:
    """Return a 1D float vector of fixed length for this mol, or None on failure."""
    # TODO: replace with your physics/feature extraction
    m = Chem.AddHs(mol)
    return np.zeros((VECTOR_SIZE,), dtype=np.float32)

def similarity_matrix(X: np.ndarray) -> np.ndarray:
    """Return an NxN similarity matrix in [0,1]."""
    # default cosine in [0,1]
    X = X.astype(np.float32, copy=False)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    S = (X / norms) @ (X / norms).T
    return 0.5 * (S + 1.0)  # map [-1,1]→[0,1]

