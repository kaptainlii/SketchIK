"""Exact membership at random/nextafter boundaries, using the existing oracle."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from conservative_evidence import coarse_convex_inside_distances
from cpu_math import blas_scope
from fast_evidence import convex_inside_distances


@pytest.mark.parametrize('scale', [1e-3, 1., 1e3])
@pytest.mark.parametrize('count', [1, 64, 4095, 4096, 4100, 8200])
def test_membership_matches_original_at_surface_and_block_boundaries(scale, count):
    rng = np.random.default_rng(20261130)
    vertices = rng.normal(size=(130, 3))
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    vertices *= scale
    hull = ConvexHull(vertices)
    equations = hull.equations
    centers = vertices[hull.simplices].mean(axis=1)
    boundary = centers + .004 * equations[:, :3]
    points = np.vstack([rng.uniform(-2*scale, 2*scale, (count, 3)),
                       boundary, np.nextafter(boundary, np.inf),
                       np.nextafter(boundary, -np.inf),
                       boundary + equations[:, :3] * 1e-13,
                       boundary - equations[:, :3] * 1e-13])
    original_points = points.copy()
    original_equations = equations.copy()
    with blas_scope():
        native, distances = convex_inside_distances(points, equations, .004)
        selected, new_distances = coarse_convex_inside_distances(points, equations, .004)
    np.testing.assert_array_equal(native, selected)
    np.testing.assert_allclose(distances, new_distances, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(points, original_points)
    np.testing.assert_array_equal(equations, original_equations)


def test_empty_points_are_preserved():
    equations = ConvexHull(np.random.default_rng(7).normal(size=(20, 3))).equations
    mask, distances = coarse_convex_inside_distances(np.empty((0, 3)), equations, .004)
    assert mask.shape == (0,) and distances.shape == (0,)


def test_other_dtypes_use_original_predicate_verbatim():
    rng = np.random.default_rng(7)
    equations = ConvexHull(rng.normal(size=(20, 3))).equations.astype(np.float32)
    points = rng.normal(size=(50, 3)).astype(np.float32)
    expected = convex_inside_distances(points, equations, .004)
    actual = coarse_convex_inside_distances(points, equations, .004)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
