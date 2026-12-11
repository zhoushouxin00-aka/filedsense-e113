"""One-view O(3) augmentation in the existing per-sample RNG context."""
import numpy as np
import torch
from ase.stress import voigt_6_to_full_3x3_stress
from orb_models.dataset.augmentations import rand_matrix
from orb_models.utils import to_numpy


def transform_orthogonal(atoms, matrix):
    """Apply a row-vector transform to positions/cell/forces and rank-2 stress."""
    q = np.asarray(matrix, dtype=np.float64)
    if q.shape != (3, 3) or not np.isfinite(q).all() or not np.allclose(q.T@q, np.eye(3), atol=2e-12, rtol=2e-12):
        raise ValueError('augmentation requires an orthogonal 3x3 matrix')
    atoms.positions = atoms.positions @ q
    atoms.set_cell(atoms.cell.array @ q)
    atoms.info.setdefault('graph_features', {})['random_rotation_matrix'] = torch.from_numpy(q.copy())
    for kind in ('features', 'targets'):
        for key, value in atoms.info.get('node_'+kind, {}).items():
            if 'forces' in key:
                data = to_numpy(value)
                valid = ~np.isnan(data)
                if np.isinf(data).any() or np.any(valid.any(-1) != valid.all(-1)):
                    raise ValueError('O(3) requires complete or wholly missing force vectors')
                atoms.info['node_'+kind][key] = torch.as_tensor(data@q, dtype=value.dtype)
        for key, value in atoms.info.get('graph_'+kind, {}).items():
            if 'stress' in key:
                data = to_numpy(value)
                valid = ~np.isnan(data)
                if np.isinf(data).any() or (valid.any() and not valid.all()):
                    raise ValueError('O(3) requires a complete or wholly missing stress tensor')
                full = data.reshape(3, 3) if data.size == 9 else voigt_6_to_full_3x3_stress(data).reshape(3, 3)
                result = q.T@full@q
                atoms.info['graph_'+kind][key] = torch.tensor(
                    [result[0, 0], result[1, 1], result[2, 2], result[1, 2], result[0, 2], result[0, 1]], dtype=value.dtype)


def rotate_and_invert_randomly(atoms):
    q = rand_matrix(1, dtype=torch.float64)[0].numpy()
    # Same deterministic sample/epoch RNG stream, independent of worker/rank.
    if torch.rand(()).item() < .5:
        q = -q
    transform_orthogonal(atoms, q)
