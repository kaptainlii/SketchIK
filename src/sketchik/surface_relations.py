"""Relative measurements of visible surfaces in a frozen RGB-D region."""
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .opening_dimensions import _surface_samples


def _voxel_sample(points, size):
    indices = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)[1]
    return points[indices]


def _patches(points, link):
    pairs = cKDTree(points).query_pairs(link, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(points), len(points)))
    labels = connected_components(graph, directed=False)[1]
    for label in np.flatnonzero(np.bincount(labels) >= 25):
        yield points[labels == label]


def _sample_region(frame, bounds, *, stride=2):
    """Limit native normal estimation to the projected world window."""
    transform = frame['world_from_camera']
    corners = np.asarray(list(product(*zip(*bounds))))
    camera = (corners - transform[:3, 3]) @ transform[:3, :3]
    height, width = frame['depth_m'].shape
    if np.all(camera[:, 2] <= 0):
        return np.empty((0, 3)), np.empty((0, 3))
    if np.all(camera[:, 2] > 0):
        projected = camera @ frame['K'].T
        uv = projected[:, :2] / projected[:, 2, None]
        lo = np.maximum(0, np.floor(uv.min(axis=0) - 2))
        hi = np.minimum([width, height], np.ceil(uv.max(axis=0) + 3))
        if np.any(hi - lo < 3):
            return np.empty((0, 3)), np.empty((0, 3))
        window = np.r_[lo, hi].astype(int).tolist()
    else:
        window = [0, 0, width, height]
    return _surface_samples(frame, window, stride=stride)


def _orientations(normals):
    bins, counts = np.unique(np.rint(normals / .18).astype(int), axis=0, return_counts=True)
    directions = []
    for index in np.argsort(-counts, kind='stable'):
        if counts[index] < 25 or len(directions) == 8:
            break
        seed = bins[index] / np.linalg.norm(bins[index])
        aligned = np.einsum('ij,j->i', normals, seed) > .983
        if aligned.sum() < 60:
            continue
        normal = np.median(normals[aligned], axis=0)
        normal /= np.linalg.norm(normal)
        if all(normal @ existing < .983 for existing in directions):
            directions.append(normal)
            yield normal


def _plane_protrusions(plane, points, normal, basis):
    offset = float(np.median(plane[:, 2]))
    lo, hi = np.quantile(plane[:, :2], [.01, .99], axis=0)
    extent = hi - lo
    if min(extent) < .035 or len(plane) * .003**2 < .2 * np.prod(extent):
        return
    in_projection = np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)
    depth = points[:, 2] - offset
    # Scale the search to the observed reference surface. A component reaching
    # the search boundary cannot supply its full visible protrusion.
    search_depth = float(np.clip(.5 * max(extent), .04, .20))
    forward = points[in_projection & (depth >= .006) & (depth <= search_depth)]
    for part in _patches(forward, .009):
        signed = part[:, 2] - offset
        if signed.min() > .012 or signed.max() >= search_depth - .003:
            continue
        # Require nearby observed support on the plane at the component base.
        near = part[signed <= .012]
        on_plane = cKDTree(plane[:, :2]).query(near[:, :2], distance_upper_bound=.014)[0]
        if np.count_nonzero(np.isfinite(on_plane)) < 3:
            continue
        protrusion = float(np.quantile(signed, .99))
        if protrusion < .012:
            continue
        witness = part[np.argmin(np.abs(signed - protrusion))]
        yield {'plane_reference_world_m': (np.r_[np.median(plane[:, :2], axis=0), offset] @ basis.T).round(4).tolist(),
            'outward_normal_world': normal.round(5).tolist(),
            'protrusion_observed_p99_m': round(protrusion, 4),
            'observed_part_witness_world_m': (witness @ basis.T).round(4).tolist(),
            'support_voxels': len(part)}


def observed_surface_relations(points, frames, *, source_step, observation_id, alignment_planes=None):
    """Find local plane/protrusion candidates without assigning part identity.

    Points must be robot-filtered, local, and come from the same frozen instant
    as the RGB-D. World normals may face any direction.
    """
    result = {'source_step': source_step, 'observation_id': observation_id, 'candidates': [],
        'scope': 'Relative to a visible local plane in this region. Part identity, attachment, '
                 'hidden surfaces and closure state are unknown.'}
    if len(points) < 60 or not frames or any(frame['step'] != source_step for frame in frames):
        return result
    points = _voxel_sample(np.asarray(points, dtype=float), .003)
    tree = cKDTree(points)
    bounds = (points.min(axis=0), points.max(axis=0))
    samples, normals = [], []
    for frame in frames:
        xyz, axes = _sample_region(frame, bounds)
        # Match the robot-filtered region before accepting original depth normals.
        keep = np.isfinite(tree.query(xyz, distance_upper_bound=.004)[0])
        samples.append(xyz[keep])
        normals.append(axes[keep])
    samples, normals = np.concatenate(samples), np.concatenate(normals)
    candidates = []
    for normal in _orientations(normals):
        seed = np.eye(3)[np.argmin(np.abs(normal))]
        tangent = np.cross(seed, normal)
        tangent /= np.linalg.norm(tangent)
        basis = np.column_stack([tangent, np.cross(normal, tangent), normal])
        aligned = samples[np.einsum('ij,j->i', normals, normal) > .99] @ basis
        region = points @ basis
        bins, counts = np.unique(np.rint(aligned[:, 2] / .004).astype(int), return_counts=True)
        for index in np.argsort(-counts, kind='stable')[:6]:
            if counts[index] < 45:
                break
            slab = aligned[np.abs(aligned[:, 2] - bins[index] * .004) <= .003]
            for plane in _patches(_voxel_sample(slab, .003), .012):
                if len(plane) >= 48:
                    protrusions = list(_plane_protrusions(plane, region, normal, basis))
                    candidates.extend(protrusions)
                    # Parallel moving/reference patches need not have handles
                    # or any connected relief. Protrusion reporting is separate.
                    if alignment_planes is not None:
                        alignment_planes.append((basis, plane))
    for candidate in sorted(candidates, key=lambda item: -item['support_voxels']):
        witness = np.asarray(candidate['observed_part_witness_world_m'])
        if all(np.linalg.norm(witness - other['observed_part_witness_world_m']) >= .018
               or abs(candidate['protrusion_observed_p99_m'] - other['protrusion_observed_p99_m']) >= .008
               for other in result['candidates']):
            result['candidates'].append(candidate)
        if len(result['candidates']) == 4:
            break
    return result
