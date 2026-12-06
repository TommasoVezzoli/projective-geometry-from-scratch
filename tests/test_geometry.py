"""Checks on synthetic scenes where the true geometry is known."""

import numpy as np

from geometry.epipolar import eight_point, sampson_distance
from geometry.metrology import height_from_reference, horizon, vanishing_point

rng = np.random.default_rng(0)
K = np.array([[1200.0, 0, 960], [0, 1200.0, 540], [0, 0, 1]])


def rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    x = (P @ np.hstack([X, np.ones((len(X), 1))]).T).T
    return x[:, :2] / x[:, 2:]


def skew(t: np.ndarray) -> np.ndarray:
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def test_eight_point_recovers_true_fundamental_matrix():
    R, t = rotation(0.05, -0.2, 0.03), np.array([1.0, 0.1, 0.2])
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t[:, None]])
    X = rng.uniform([-2, -2, 4], [2, 2, 10], size=(50, 3))
    x1, x2 = project(P1, X), project(P2, X)

    F_true = np.linalg.inv(K).T @ skew(t) @ R @ np.linalg.inv(K)
    F_true /= np.linalg.norm(F_true)
    F = eight_point(x1, x2)

    assert np.isclose(abs(np.sum(F * F_true)), 1.0, atol=1e-6)  # equal up to sign
    assert np.linalg.matrix_rank(F, tol=1e-8) == 2
    assert sampson_distance(F, x1, x2).max() < 1e-8


def test_normalisation_helps_with_pixel_noise():
    R, t = rotation(0.02, 0.15, 0.0), np.array([-1.0, 0.0, 0.1])
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t[:, None]])
    X = rng.uniform([-2, -2, 4], [2, 2, 10], size=(100, 3))
    x1 = project(P1, X) + rng.normal(0, 0.5, size=(100, 2))
    x2 = project(P2, X) + rng.normal(0, 0.5, size=(100, 2))

    err_norm = np.median(sampson_distance(eight_point(x1, x2, normalize=True), x1, x2))
    err_raw = np.median(sampson_distance(eight_point(x1, x2, normalize=False), x1, x2))
    assert err_norm < 1.0
    assert err_norm <= err_raw


def test_height_from_reference_on_synthetic_scene():
    # Camera 1.6 m high, tilted down, looking along +Z; ground plane is y = 0 (y up)
    R = rotation(-0.25, 0.3, 0.02) @ np.diag([1.0, -1.0, 1.0])
    C = np.array([0.0, 1.6, -6.0])
    P = K @ np.hstack([R, (-R @ C)[:, None]])
    h = lambda X: np.append(project(P, np.atleast_2d(X))[0], 1.0)

    # Vertical poles and two families of parallel ground lines
    v_vert = vanishing_point([(h([x, 0, z]), h([x, 2.5, z])) for x, z in [(-2, 3), (1, 5), (3, 2)]])
    v1 = vanishing_point([(h([x, 0, 0]), h([x, 0, 8])) for x in (-2, 0, 2)])
    v2 = vanishing_point([(h([-3, 0, z]), h([3, 0, z])) for z in (1, 4, 7)])

    ref_foot, ref_head = h([1.5, 0, 6]), h([1.5, 1.87, 6])
    tgt_foot, tgt_head = h([-1.0, 0, 2]), h([-1.0, 1.74, 2])

    est, _ = height_from_reference(ref_foot, ref_head, tgt_foot, tgt_head, v_vert, horizon(v1, v2), 187)
    assert abs(est - 174) < 0.5
