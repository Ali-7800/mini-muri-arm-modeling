import numpy as np
from elastica._rotations import _inv_rotate
from elastica._linalg import _batch_cross, _batch_matvec, _batch_norm
from numba import njit

@njit(cache=True)
def compute_bending_directors_from_positions(positions,normal):
    position_diff = positions[..., 1:] - positions[..., :-1]
    lengths = _batch_norm(position_diff)
    tangents = position_diff / lengths
    n_elements = len(lengths)
    directors = np.zeros((3, 3, n_elements))
    # Construct directors using tangents and normal
    directors[0, ...] += normal.reshape((3,1))
    directors[1, ...] = _batch_cross(tangents, directors[0, ...])
    directors[2, ...] = tangents
    return directors

@njit(cache=True)
def compute_properties(positions,normal):
    position_diff = positions[..., 1:] - positions[..., :-1]
    lengths = _batch_norm(position_diff)
    tangents = position_diff / lengths
    n_elements = len(lengths)
    directors = np.zeros((3, 3, n_elements))
    # Construct directors using tangents and normal
    directors[0,...] += normal.reshape((3,1))
    directors[2,...] = tangents.copy()
    directors[1,...] = _batch_cross(directors[2,...], directors[0,...])
    voronoi_lengths = 0.5 * (
        lengths[1:] + lengths[:-1]
    )
    return lengths,voronoi_lengths,directors

@njit(cache=True)
def compute_sigma_kappa(positions,director_collection,rest_lengths,rest_voronoi_lengths):
    diff       = positions[:, 1:] - positions[:, :-1]
    lengths    = _batch_norm(diff) + 1e-14
    tangents   = diff / lengths
    dilatation = lengths / rest_lengths
    z = np.array([0., 0., 1.]).reshape(3, 1)
    sigma = dilatation * _batch_matvec(director_collection, tangents) - z
    kappa = _inv_rotate(director_collection) / rest_voronoi_lengths
    return sigma,kappa

from scipy.interpolate import UnivariateSpline
def arc_length_parameterize(positions):

    d = np.diff(positions, axis=1)

    ds = np.linalg.norm(d, axis=0)

    s = np.concatenate([[0], np.cumsum(ds)])

    s /= s[-1]

    return s

def fit_smoothing_splines(positions, smooth=1e-5,k=3):

    s = arc_length_parameterize(positions)

    splines = [
        UnivariateSpline(
            s,
            positions[i],
            k=k,
            s=smooth,
        )
        for i in range(3)
    ]

    return splines
