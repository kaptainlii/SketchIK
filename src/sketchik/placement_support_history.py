"""Retain only measured support with corroborated current visibility."""

from copy import copy

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _attached_patch(points, anchor):
    if not len(points):
        return points
    cells = np.rint(points / .002).astype(int)
    _, first = np.unique(cells, axis=0, return_index=True)
    points = points[np.sort(first)]
    tree = cKDTree(points)
    distance, index = tree.query(anchor)
    if distance > .004:
        return points[:0]
    neighbors = tree.query_pairs(.009, output_type='ndarray')
    graph = coo_matrix((np.ones(len(neighbors), dtype=bool), neighbors.T),
                      shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    return points[labels == labels[index]]


def _depth_hits(frame, points):
    pose = frame['world_from_camera']
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    indices = np.flatnonzero(local[:, 2] > .04)
    homogeneous = local[indices] @ frame['K'].T
    pixels = np.rint(homogeneous[:, :2] / homogeneous[:, 2, None]).astype(int)
    depth = frame['depth_m']
    visible = np.all((pixels >= 0) & (pixels < depth.shape[::-1]), axis=1)
    indices, pixels = indices[visible], pixels[visible]
    measured = depth[pixels[:, 1], pixels[:, 0]]
    valid = np.isfinite(measured) & (measured > 0.)
    indices, pixels, measured = indices[valid], pixels[valid], measured[valid]
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(frame['K']).T
    return indices, measured - local[indices, 2], (rays * measured[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def _selected_group(view, provenance, state, *, since_step=0):
    group = provenance.get('cloud_group_id', 0)
    if (group <= 0 or not view.get('selectable') or view.get('coordinate_estimate')
            or not view.get('point_group_ids_file') or not view.get('sources')):
        return np.empty((0, 3))
    if view['view_id'] != provenance.get('cloud_view_id'):
        return np.empty((0, 3))
    with np.load(view['point_group_ids_file']) as data:
        groups = data['point_group_ids']
    with np.load(view['cloud_file']) as data:
        points = data['world_xyz_m']
        sources = data['source_index']
    index = provenance.get('cloud_point_index')
    anchor = np.asarray(provenance.get('anchor_world_xyz_m'))
    if (points.ndim != 2 or points.shape[1] != 3 or groups.shape != (len(points),)
            or sources.shape != (len(points),) or anchor.shape != (3,)
            or not isinstance(index, (int, np.integer)) or not (0 <= index < len(points)) or groups[index] != group
            or not np.allclose(points[index], anchor, atol=1e-8, rtol=0)):
        return np.empty((0, 3))
    available = [i for i, source in enumerate(view['sources'])
                 if since_step <= source.get('source_step', -1) <= state['step']]
    if sources[index] not in available:
        return np.empty((0, 3))
    selected = points[(groups == group) & np.isin(sources, available)]
    return selected[np.isfinite(selected).all(axis=1)]


def _selected_observed_samples(view, provenance, state, *, support_anchor=None, since_step=0):
    points = _selected_group(view, provenance, state, since_step=since_step)
    if not len(points):
        return points
    anchor = np.asarray(provenance['anchor_world_xyz_m'] if support_anchor is None else support_anchor)
    within = ((np.abs(points[:, 2] - anchor[2]) <= .004)
              & (np.linalg.norm(points[:, :2] - anchor[:2], axis=1) <= .18))
    return _attached_patch(points[within], anchor)


def _current_visibility(clearance, state, samples):
    seen = np.zeros(len(samples), dtype=bool)
    obstructed = np.zeros_like(seen)
    conflicted = np.zeros_like(seen)
    observed_carry = clearance._matched_carried
    carried = cKDTree(observed_carry[0]) if observed_carry is not None and len(observed_carry[0]) else None
    for frame in clearance.source_frames:
        sources, residual, current = _depth_hits(frame, samples)
        valid_depth = abs(residual) <= .008
        behind = residual < -.008
        robot = ~clearance.non_robot_mask(current, state, margin=.004)
        held = (carried.query(current,distance_upper_bound=.008)[0] <= .008
                if carried is not None else np.zeros(len(current), dtype=bool))
        seen[sources[valid_depth & ~robot & ~held]] = True
        obstructed[sources[behind & (robot | held)]] = True
        conflicted[sources[residual > .008]] = True
    return seen, obstructed, conflicted


def corroborated_support_geometry(clearance, state, view, provenance):
    """Augment current obstacles with the corroborated samples of the selected patch."""
    frames = clearance.source_frames
    report = {'source_step': state['step'], 'samples_retained': 0}
    if not frames or any(frame['step'] != state['step'] for frame in frames):
        return clearance, report
    samples = _selected_observed_samples(view, provenance, state)
    if not len(samples):
        return clearance, report

    seen, obstructed, conflicted = _current_visibility(clearance, state, samples)
    retained = _attached_patch(samples[(seen | obstructed) & ~conflicted], provenance['anchor_world_xyz_m'])
    report.update(samples_in_original_patch=len(samples), samples_retained=len(retained),
                  contradicted=int(np.count_nonzero(conflicted)), view_id=view['view_id'])
    if not len(retained):
        return clearance, report
    combined = copy(clearance)
    combined.points = np.vstack((clearance.points, retained))
    combined.colors = None  # The appended support samples only carry coordinates.
    combined.build()
    return combined, report


def reobserved_offset_support(clearance, state, view, proof, support_anchor, since_step):
    """Retrieve the same supporting plane through known occlusion at release."""
    from scipy.spatial.transform import Rotation
    from .placement_repair import bottom_probes

    samples = _selected_observed_samples(view, proof, state, support_anchor=support_anchor, since_step=since_step)
    if not len(samples):
        return samples
    seen, occluded, contradicted = _current_visibility(clearance, state, samples)
    seen &= ~contradicted
    if contradicted.any():
        held = Rotation.from_quat(state['quaternion_xyzw']).apply(clearance.carried_local) + state['position']
        footprint = bottom_probes(held[held[:, 2] <= held[:, 2].min() + .008, :2])
        if footprint is None or (cKDTree(footprint[0]).query(samples[contradicted, :2])[0] <= .004).any():
            return samples[:0]
    visible_nearby = samples[seen & (np.linalg.norm(samples[:, :2] - support_anchor[:2], axis=1) <= .09), :2]
    if (len(visible_nearby) < 12
            or np.linalg.matrix_rank(visible_nearby - visible_nearby.mean(0), tol=.012) < 2):
        return samples[:0]
    return _attached_patch(samples[(seen | occluded) & ~contradicted], support_anchor)


def stopped_destination_overlap(clearance, state, view, provenance, *, since_step):
    """Compare the measured stop with the selected rigid destination across occlusion."""
    from .placement_pair import has_current_dual_depth

    if clearance is None or not has_current_dual_depth(clearance, state):
        return None
    clearance.set_state(state)
    if not clearance.check_q(state['q'])['observed_clearance_passed']:
        return None
    group = _selected_group(view, provenance, state, since_step=since_step)
    if not len(group):
        return None
    _, first = np.unique(np.floor(group / .004).astype(int), axis=0, return_index=True)
    samples = group[first]
    seen, obstructed, contradicted = _current_visibility(clearance, state, samples)
    visible = seen & ~contradicted
    hidden = obstructed & ~seen & ~contradicted
    if not np.any(visible) or not np.any(hidden):
        return None
    augmented = copy(clearance)
    augmented.points = np.vstack((clearance.points, samples[visible | hidden]))
    augmented.colors = None
    augmented.build()
    augmented.set_state(state)
    witness = augmented.check_q(state['q'])
    if witness['observed_clearance_passed']:
        return None
    return {'source_step': state['step'], 'view_id': view['view_id'],
            'group_id': provenance['cloud_group_id'], 'current_depth_matches': int(visible.sum()),
            'occluded_by_robot_or_held': int(hidden.sum()), 'contradicted_excluded': int(contradicted.sum()),
            'overlap': witness,
            'scope': 'Measured robot pose against earlier destination surfaces corroborated by current depth or known occlusion. Physical contact is unconfirmed.'}
