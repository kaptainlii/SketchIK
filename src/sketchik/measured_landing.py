"""Reconcile one offset placement with the surface observed under its final footprint."""
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .placement_pair import has_current_dual_depth
from .placement_repair import _held_identity, bottom_probes
from .placement_support_history import _attached_patch, _current_visibility, _selected_group
from .pose_binding import compile_binding


def landing_waypoints(stage, index):
    step = stage['plan']['steps'][index]
    locations, selections = stage['locations'], stage['selections']
    if (step.get('primitive') != 'move' or step.get('allow_local_detour') is not True
            or not step.get('reference_target_id') or step['reference_target_id'] == step['target_id']
            or 'linear_push' in step or 'grasp_pose_slack' in step):
        return None
    semantic = locations[index]['semantic_step_index']
    members = [i for i, loc in enumerate(locations) if loc['semantic_step_index'] == semantic]
    last = members[-1]
    following = stage['plan']['steps'][last + 1:last + 2]
    if (not following or following[0]['primitive'] != 'set_gripper' or following[0].get('command') != 'open'
            or following[0].get('target_id') != step['target_id']
            or any(s.get('max_position_m', 0.) <= 0 for s in step.get('endpoint_slack', ()))):
        return None
    conditions = stage.get('conditions')
    if conditions is not None and (len(conditions) <= last + 1 or any(
            (conditions[i] or {}).get('kind', 'always') not in ('always', 'previous_motion_converged')
            for i in [*members, last + 1])):
        return None
    final = selections[last]
    anchor = final.get('anchor', {})
    if (anchor.get('kind') != 'cloud_point' or not anchor.get('group_id')
            or not 0 <= final['offset_m'][2] <= .008 or np.linalg.norm(final['offset_m'][:2]) <= .009):
        return None
    orientation = final['orientation']
    if not isinstance(orientation, dict) or 'rpy_delta_tool_rad' in orientation:
        return None
    for i in members:
        s = selections[i]
        if (s.get('anchor') != anchor or s.get('reference') != 'held_bottom'
                or s.get('offset_frame') != 'world' or s.get('orientation') != orientation
                or s['offset_m'][2] < final['offset_m'][2]):
            return None
    return members


def measured_floor(group, anchor, bottom_world, object_height, clearance_z):
    """Find a single observed level covering a displaced bottom. Return only a necessary upward correction."""
    if len(group) < 12:
        return None
    _, first = np.unique(np.floor(group / .003).astype(int), axis=0, return_index=True)
    points = group[first]
    near = points[np.linalg.norm(points - anchor, axis=1) <= .008]
    if len(near) < 6:
        return None
    _, singular, axes = np.linalg.svd(near - near.mean(0), full_matrices=False)
    if singular[1] <= .001 or singular[-1] > .45 * singular[1] or abs(axes[-1, 2]) > .35:
        return None
    footprint = bottom_probes(bottom_world)
    if footprint is None:
        return None
    probes, _ = footprint
    low, high = bottom_world.min(0), bottom_world.max(0)
    patch = points[(abs(points[:, 2] - anchor[2]) <= object_height / 2)
                   & np.all((points[:, :2] >= low - .008) & (points[:, :2] <= high + .008), axis=1)]
    levels = []
    for cell in np.unique(np.floor(patch[:, 2] / .004)):
        layer = patch[abs(patch[:, 2] - (cell + .5) * .004) <= .004]
        if len(layer) < 12:
            continue
        normal = np.linalg.svd(layer - layer.mean(0), full_matrices=False)[2][-1]
        if abs(normal[2]) >= .98 and (cKDTree(layer[:, :2]).query(probes)[0] <= .008).all():
            levels.append(np.median(layer[:, 2]))
    if not levels or np.ptp(levels) > .008:
        return None
    height = float(np.median(levels))
    if height - anchor[2] - clearance_z <= .005:
        return None
    # Only use the connected floor patch nearest the intended centre, including
    # a narrow surround where both current cameras may see past the held object.
    reach = max(.012, min(.045, np.linalg.norm(high - low) / 2))
    lower = np.minimum(anchor, np.r_[low, height]) - reach
    upper = np.maximum(anchor, np.r_[high, height]) + reach
    corridor = points[np.all((points >= lower) & (points <= upper), axis=1)]
    connected = _attached_patch(corridor, anchor)
    band = connected[(abs(connected[:, 2] - height) <= .004)
                     & np.all((connected[:, :2] >= low - reach) & (connected[:, :2] <= high + reach), axis=1)]
    patch = _attached_patch(band, np.r_[probes.mean(0), height])
    if not len(patch) or (cKDTree(patch[:, :2]).query(probes)[0] > .008).any():
        return None
    return height, patch, probes


def observed_landing(stage, index, hub, clearance, members):
    final = members[-1]
    selection = stage['selections'][final]
    state = hub.robot.state()
    owner = stage['plan']['steps'][final]['reference_target_id']
    held = _held_identity(hub, stage['plan']['steps'][final]['target_id'])
    view_id = selection['anchor']['view_id']
    artifacts = getattr(hub, 'single_a_artifacts', None)
    packet = stage['frozen_packets'][final]
    if (held is None or artifacts is None or artifacts.owners.get(view_id) != owner
            or packet.get('operation_reference_target_id') != owner or not has_current_dual_depth(clearance, state)
            or packet.get('retained_cloud_point_bindings')):
        return None
    views = stage['cloud_views'][final]
    view = next((v for v in views if v['view_id'] == view_id), None)
    if view is None:
        return None
    pose, audit = compile_binding(selection, packet, None, clearance.carried_local, views)
    if audit.get('binding_scope') or audit.get('coordinate_estimate'):
        return None
    since = hub.journal.data.get('objects', {}).get(owner, {}).get('invalidated_at_step') or 0
    group = _selected_group(view, audit, state, since_step=since)
    anchor = np.asarray(audit['anchor_world_xyz_m'])
    xyz = Rotation.from_quat(pose['quaternion_xyzw']).apply(clearance.carried_local) + pose['position']
    bottom = xyz[xyz[:, 2] <= xyz[:, 2].min() + .008, :2]
    found = measured_floor(group, anchor, bottom, np.ptp(xyz[:, 2]), selection['offset_m'][2])
    if found is None:
        return None
    height, patch, probes = found
    seen, hidden, conflict = _current_visibility(clearance, state, patch)
    seen &= ~conflict
    current = seen if index == final else ((seen | hidden) & ~conflict)
    if not current.any() or seen.sum() < 12:
        return None
    nearby = patch[seen, :2]
    distances = cKDTree(nearby).query(probes)[0]
    if (np.linalg.matrix_rank(nearby - nearby.mean(0), tol=.012) < 2
            or distances.min() > .030
            or (cKDTree(patch[current, :2]).query(probes)[0] > .008).any()
            or (conflict.any() and (cKDTree(patch[conflict, :2]).query(probes)[0] <= .004).any())):
        return None
    return {'height_shift_m': float(height - anchor[2]), 'support_world_m': [
        float(anchor[0] + selection['offset_m'][0]), float(anchor[1] + selection['offset_m'][1]), height],
        'view_id': view_id, 'group_id': audit['cloud_group_id'], 'held_reference': held,
        'source_step': state['step'], 'current_plane_samples': int(seen.sum()),
        'footprint_samples': len(probes), 'direct_footprint_coverage': float((distances <= .008).mean())}


def select_landing_height(stage, index, hub, clearance, *, supported_carry, stopped_move):
    """Start at the first waypoint only, and revalidate the same correction at every real entry."""
    from .task_execution import BindingUnavailable

    members = landing_waypoints(stage, index)
    if not members:
        return None, False
    first = index == members[0] and not stopped_move
    prior = None
    if stopped_move:
        prior = stopped_move['compiled']['audit'].get('measured_landing')
    elif not first and stage.get('execution_receipts'):
        preceding = stage['execution_receipts'][-1]
        prior = (preceding['result'].get('local_transit_detour') or {}).get('measured_landing')
        if prior and (preceding['location']['semantic_step_index'] != stage['locations'][index]['semantic_step_index']
                or preceding['location']['waypoint_index'] + 1 != stage['locations'][index]['waypoint_index']
                or preceding['source_step'] != hub.robot.steps or preceding['result'].get('converged') is not True):
            raise BindingUnavailable('Measured landing height is not from the actual preceding waypoint')
    measured = None
    if supported_carry and (first or prior):
        started = perf_counter()
        try:
            measured = observed_landing(stage, index, hub, clearance, members)
        except (OSError, KeyError, ValueError):
            pass  # Missing evidence cannot authorize a new correction.
        if measured is not None:
            measured = {**measured, 'measurement_wall_s': perf_counter() - started}
    if prior and (measured is None or any(prior[k] != measured[k] for k in
            ('view_id', 'group_id', 'held_reference', 'support_world_m'))):
        raise BindingUnavailable('The previously measured offset landing is no longer supported at this waypoint')
    return measured, first
