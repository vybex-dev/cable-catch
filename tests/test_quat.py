import numpy as np
import pytest

from sim import quat


def random_quats(n=50):
    q = np.random.default_rng(1).normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def test_quarter_turn_about_z_takes_x_to_y():
    q = quat.from_rotation_vector(np.array([[0.0, 0.0, np.pi / 2]]))
    np.testing.assert_allclose(quat.to_matrix(q)[0] @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_matrices_are_rotations():
    m = quat.to_matrix(random_quats())
    np.testing.assert_allclose(m @ m.transpose(0, 2, 1), np.broadcast_to(np.eye(3), m.shape), atol=1e-12)
    assert np.linalg.det(m) == pytest.approx(1.0)


def test_multiply_composes_rotations():
    a, b = random_quats(), random_quats()[::-1]
    np.testing.assert_allclose(quat.to_matrix(quat.multiply(a, b)), quat.to_matrix(a) @ quat.to_matrix(b), atol=1e-12)


def test_cross_matches_numpy():
    a, b = np.random.default_rng(2).normal(size=(2, 7, 4, 3))
    np.testing.assert_allclose(quat.cross(a, b), np.cross(a, b))


def test_integrate_constant_rate():
    q = quat.identity(1)
    for _ in range(200):
        q = quat.integrate(q, np.array([[0.3, 0.0, 0.0]]), 0.005)
    np.testing.assert_allclose(q, quat.from_rotation_vector(np.array([[0.3, 0.0, 0.0]])), atol=1e-12)
