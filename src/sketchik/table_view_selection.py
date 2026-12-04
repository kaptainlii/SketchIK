"""Geometric next-view scoring for a table with no semantic bindings yet."""

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter


CELL_M = .02


def _project(points, camera, intrinsic):
    camera = np.asarray(camera)
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    z = local[:, 2]
    return (local @ np.asarray(intrinsic).T)[:, :2] / np.maximum(z[:, None], .0001), z


def _seen_by_depth(points, frames):
    seen = np.zeros(len(points), dtype=bool)
    for frame in frames:
        depth = np.asarray(frame['depth_m'])
        pixels, z = _project(points, frame['world_from_camera'], frame['K'])
        valid = (z > .05) & (pixels >= 1).all(axis=1) & (pixels < np.array(depth.shape[::-1]) - 1).all(axis=1)
        u, v = np.rint(pixels[valid]).astype(int).T
        observed = depth[v, u]
        seen[valid] |= np.isfinite(observed) & (observed > 0) & (z[valid] <= observed + .012)
    return seen


def _probe_table(scene, geometry, frames):
    # The scan geometry includes a display margin. Probe the support window.
    low = np.asarray(geometry['display_xy_min_m']) + .03
    high = np.asarray(geometry['display_xy_max_m']) - .03
    desk = geometry['observed_table_height_m']
    origin = np.floor(low / CELL_M).astype(int)
    extent = np.ceil(high / CELL_M).astype(int) - origin
    xy_cells = np.floor(scene[:, :2] / CELL_M).astype(int) - origin
    inside = ((xy_cells >= 0) & (xy_cells < extent)).all(axis=1) & (scene[:, 2] >= desk - .012)
    top = np.full(tuple(extent), -np.inf)
    np.maximum.at(top, tuple(xy_cells[inside].T), scene[inside, 2] - desk)
    xy = (np.indices(extent).reshape(2, -1).T + origin + .5) * CELL_M
    raised = top > .025
    edge = binary_dilation(raised) & ~raised
    unknown = ~np.isfinite(top)
    floor = np.c_[xy[unknown.ravel()], np.full(unknown.sum(), desk)]
    floor_weights = np.where(edge[unknown], 1.8, 1.)
    local_height = maximum_filter(top, size=3)
    around = edge & (local_height > .03)
    heights = np.maximum(.017, np.array([[.30], [.65], [1.08]]) * local_height[around])
    neighbours = np.c_[np.tile(xy[around.ravel()], (3, 1)), desk + heights.ravel()]
    weights = np.broadcast_to(np.array([[.30], [.35], [.55]]), heights.shape).ravel()
    unseen = ~_seen_by_depth(neighbours, frames)
    return (np.concatenate((floor, neighbours[unseen])),
        np.concatenate((floor_weights, weights[unseen])), int(unknown.sum()), top.size)


def _visible_gain(probes, weights, points, camera, wrist):
    scale = 8
    intrinsic = np.asarray(wrist['K'], dtype=float).copy()
    intrinsic[:2] /= scale
    h, w = np.asarray(wrist['depth_m'].shape) // scale

    def in_frame(xyz, margin):
        pixels, z = _project(xyz, camera, intrinsic)
        inside = (z > .04) & (pixels >= margin).all(axis=1) & (pixels < np.array([w, h]) - margin).all(axis=1)
        return inside, pixels[inside].astype(int).T, z[inside]

    _, (u, v), z = in_frame(points, 0)
    buffer = np.full((h, w), np.inf)
    np.minimum.at(buffer, (v, u), z)
    buffer = minimum_filter(buffer, size=3, mode='nearest')
    visible, (u, v), z = in_frame(probes, 3)
    return float(weights[visible][z <= buffer[v, u] + .015].sum())


def rank_views(candidates, scene, geometry, frames, state, wrist):
    """Score what may be seen from each pose using only newly accumulated evidence.

    Probe locations are hypothetical. The persisted scene uses actual depth only.
    """
    probes, weights, unknown, grid_cells = _probe_table(scene, geometry, frames)
    low = np.asarray(geometry['display_xy_min_m']) - .06
    high = np.asarray(geometry['display_xy_max_m']) + .06
    points = scene[((scene[:, :2] >= low) & (scene[:, :2] <= high)).all(axis=1)]
    threshold = max(9., .009 * grid_cells)
    ranked = []
    for direction, poses in candidates.items():
        for pose_index, pose in enumerate(poses):
            travel = np.linalg.norm(np.asarray(pose['position']) - state['position'])
            if travel < .055:
                continue
            gain = _visible_gain(probes, weights, points, pose['world_from_camera'], wrist)
            if gain < threshold:
                continue
            ranked.append({**pose, 'direction': direction, 'pose_index': pose_index,
                'predicted_gain': gain, 'adaptive_score': gain / (1. + .65 * travel)})
    ranked.sort(key=lambda pose: -pose['adaptive_score'])
    if ranked:
        # Lead with the most informative pose. Spend the next IK checks on
        # shorter eligible distances across directions before retrying distant
        # poses with similar geometry and reachability.
        closest = {}
        for pose in ranked:
            name = pose['direction']
            if name not in closest or pose['standoff_m'] < closest[name]['standoff_m']:
                closest[name] = pose
        shortlist = sorted(closest.values(), key=lambda pose: -pose['adaptive_score'])
        leading = [ranked[0], *(pose for pose in shortlist if pose is not ranked[0])]
        used = {id(pose) for pose in leading}
        ranked = leading + [pose for pose in ranked if id(pose) not in used]
    return ranked, {'unobserved_xy_cells': unknown, 'grid_cells': int(grid_cells),
        'minimum_weighted_gain': threshold, 'eligible_poses': len(ranked)}
