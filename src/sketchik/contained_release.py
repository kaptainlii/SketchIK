"""Preserve an authored in-container release when the measured opening admits another height."""
from copy import copy
from time import perf_counter

import numpy as np
from scipy.ndimage import binary_fill_holes, label
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .kinematics import IKError
from .motion_record import source_state
from .placement_pair import has_current_dual_depth, support_provenance
from .placement_repair import _held_identity
from .placement_support_history import _current_visibility, _selected_group
from .primitives import ROTATION_TOLERANCE_RAD, POSITION_TOLERANCE_M

_CELL_M = .004
_DEPTH_TOLERANCE_M = .008


def enclosed_footprints(rim, visible, anchor, intended, actual):
    """Check the whole projected footprint against the same hole in the measured rim."""
    low = rim[:, :2].min(axis=0) - 2 * _CELL_M

    def cells(xy):
        return np.floor((xy - low) / _CELL_M).astype(int)

    indices = cells(rim[:, :2])
    shape = indices.max(axis=0) + 3
    if np.any(shape > 1000):
        return False
    occupied = np.zeros(tuple(shape), dtype=bool)
    occupied[tuple(indices.T)] = True
    neighbors = np.ones((3, 3), dtype=bool)
    regions, _ = label(binary_fill_holes(occupied, structure=neighbors) & ~occupied, structure=neighbors)
    at = cells(anchor[:2])
    if np.any(at < 0) or np.any(at >= shape) or regions[tuple(at)] == 0:
        return False
    region = regions[tuple(at)]
    try:
        witnesses = ConvexHull(visible[:, :2]).equations
        original = ConvexHull(intended[:, :2])
        current = ConvexHull(actual[:, :2]) if actual is not intended else original
        for outline in ((original,) if current is original else (original, current)):
            polygon = outline.points[outline.vertices]
            if np.any(polygon @ witnesses[:, :2].T + witnesses[:, 2] > 0):
                return False
            corners = cells(polygon)
            if np.any(corners < 0) or np.any(corners >= shape) or np.any(regions[tuple(corners.T)] != region):
                return False
            # Check every cell touched by the convex projection, including concave notches in the opening.
            first, last = corners.min(axis=0), corners.max(axis=0)
            grid = np.indices(tuple(last - first + 1)).reshape(2, -1).T + first
            outside = grid[regions[tuple(grid.T)] != region]
            if len(outside):
                xy = low + (outside + .5) * _CELL_M
                if np.any(np.all(xy @ outline.equations[:, :2].T + outline.equations[:, 2]
                                 <= _CELL_M / np.sqrt(2), axis=1)):
                    return False
        authored_xy = (intended[:, :2].min(axis=0) + intended[:, :2].max(axis=0)) / 2
        return bool(np.all(current.equations[:, :2] @ authored_xy + current.equations[:, 2] <= 0))
    except QhullError:
        return False


def opening_permission(stage, index, handoff, placement):
    if not placement or not placement.get('reference'):
        return None
    step = stage['plan']['steps'][index]
    following = stage['plan']['steps'][index + 1:index + 2]
    if (step['primitive'] != 'move' or not following or following[0]['primitive'] != 'set_gripper'
            or following[0].get('command') != 'open' or following[0].get('target_id') != step.get('target_id')):
        return None
    selection = stage['selections'][index]
    destination = step.get('reference_target_id')
    obj = next((o for o in handoff.get('objects', ()) if o['object_id'] == destination), {})
    conditions = stage.get('conditions', ())
    if (step.get('allow_local_detour') is False or selection['anchor']['kind'] != 'cloud_point'
            or selection['reference'] != 'held_bottom' or selection['offset_frame'] != 'world'
            or selection['orientation'] != 'preserve' or selection['offset_m'][2] <= _DEPTH_TOLERANCE_M
            or len(conditions) <= index + 1 or (conditions[index + 1] or {}).get('kind') != 'always'
            or obj.get('shape_motion') != 'rigid' or len(obj.get('component_ids', ())) != 1
            or not {'opening', 'interior_support'}.issubset(obj.get('required_surfaces', ()))):
        return None
    waypoint = stage['locations'][index]['waypoint_index']
    limit = next((entry['max_position_m'] for entry in step.get('endpoint_slack', ())
                  if entry['waypoint_index'] == waypoint), None)
    if limit == 0:
        return None
    return {'destination_id': destination, 'max_shift_m': limit}


def opening_geometry(grounder, clearance, state, views, audit, permission):
    placement = audit['placement_stop_review']
    proof = placement.get('support_anchor_provenance')
    if (not proof or proof != support_provenance(audit) or placement.get('support_at_displaced_landing')
            or placement['anchor'] != proof['anchor_world_xyz_m'] or clearance is None
            or clearance.carried_proxy is None or clearance.carried_local is None
            or not has_current_dual_depth(clearance, state)
            or placement['reference'] != _held_identity(grounder.hub, placement['target_id'])):
        return None
    view = next((v for v in views if v['view_id'] == proof['cloud_view_id']), None)
    if view is None:
        return None
    dest = permission['destination_id']
    owners = getattr(getattr(grounder, 'artifacts', None), 'owners', {})
    if owners.get(view['view_id']) != dest:
        return None
    record = grounder.hub.journal.data['objects'].get(dest, {})
    try:
        group = _selected_group(view, proof, state, since_step=record.get('invalidated_at_step') or 0)
    except (KeyError, OSError, ValueError):
        return None
    if len(group) < 3:
        return None
    clearance.set_state(state)
    height = float(np.quantile(group[:, 2], .99) - _CELL_M)
    rim = group[group[:, 2] >= height]
    seen, _, contradicted = _current_visibility(clearance, state, rim)
    matched = rim[seen & ~contradicted]
    if len(matched) < 3:
        return None
    _, indices = np.unique(np.floor(group / _CELL_M).astype(int), axis=0, return_index=True)
    sampled = group[indices]
    _, _, contradicted_samples = _current_visibility(clearance, state, sampled)
    scene = copy(clearance)
    scene.colors = None
    scene.points = np.vstack([clearance.points, sampled[~contradicted_samples]])
    scene.build()
    return height, rim[~contradicted], matched, scene


def body_at(held_local, pose):
    return Rotation.from_quat(pose['quaternion_xyzw']).apply(held_local) + pose['position']


def release_heights(bottom, top, anchor_z, rim_z):
    """Keep a body requested entirely inside below the rim; otherwise keep the bottom inserted."""
    if bottom <= anchor_z + _DEPTH_TOLERANCE_M or bottom >= rim_z - _CELL_M:
        return 0.
    edge = top if top <= rim_z + _CELL_M else bottom
    return max(0., rim_z - _CELL_M - edge)


def obstructed_drop(obstacles, held_vertices, drop):
    """Sweep the observed held convex hull down to the authored release height."""
    if drop <= 0.:
        return False
    lowered = held_vertices - [0., 0., drop]
    inside_box = np.all((obstacles >= lowered.min(axis=0)) & (obstacles <= held_vertices.max(axis=0)), axis=1)
    points = obstacles[inside_box]
    if not len(points):
        return False
    shell = ConvexHull(np.concatenate((held_vertices, lowered))).equations
    # Bound intermediate storage when a source contains a dense obstruction.
    for first in range(0, len(points), 256):
        if np.any(np.all(points[first:first + 256] @ shell[:, :3].T + shell[:, 3] <= 0, axis=1)):
            return True
    return False


def higher_release(grounder, clearance, state, views, audit, permission, goal):
    """Try only a shorter descent on the authored line, after normal route repair fails."""
    from .transit_repair import _check_route

    start = np.asarray(state['position'])
    target = np.asarray(goal['position'])
    if np.linalg.norm((start - target)[:2]) > _DEPTH_TOLERANCE_M or start[2] <= target[2]:
        return None
    geometry = opening_geometry(grounder, clearance, state, views, audit, permission)
    if geometry is None:
        return None
    height, rim, matched, scene = geometry
    anchor = np.asarray(audit['anchor_world_xyz_m'])
    intended = body_at(clearance.carried_local, goal)
    room = min(release_heights(intended[:, 2].min(), intended[:, 2].max(), anchor[2], height),
               start[2] - target[2])
    if permission['max_shift_m'] is not None:
        room = min(room, permission['max_shift_m'])
    if room < POSITION_TOLERANCE_M or not enclosed_footprints(rim, matched, anchor, intended, intended):
        return None
    vertices = intended[ConvexHull(intended).vertices]
    deadline = perf_counter() + 3.
    try:
        for rise in np.arange(POSITION_TOLERANCE_M, room + 1e-9, POSITION_TOLERANCE_M):
            if perf_counter() >= deadline:
                break
            delta = np.array([0., 0., rise])
            if obstructed_drop(scene.points, vertices + delta, rise):
                break
            candidate = {**goal, 'position': (target + delta).tolist()}
            try:
                with grounder.hub.executor.ik.limit_search(min(.6, max(.001, deadline - perf_counter()))):
                    motion = grounder.hub.executor.prepare_motion([candidate])
            except IKError:
                continue
            except RuntimeError as error:
                if str(error).startswith('Insufficient episode budget'):
                    continue
                raise
            cost = len(motion['trajectory']) + motion['settle_steps'] + audit['placement_stop_review']['release_steps']
            if cost > grounder.hub.robot.max_steps - state['step']:
                continue
            checked = _check_route(scene, motion, deadline, all_commands=True)
            if checked['status'] == 'no_overlap_at_samples':
                return motion, {'rise_m': float(rise), 'route': checked, 'chosen_goal': candidate}
    finally:
        clearance.set_state(state)
    return None


def verify_opening(grounder, stage, index, compiled, result, clearance):
    """Verify a converged landing at the real boundary before the authored unconditional open."""
    audit = compiled.get('audit') or {}
    placement = audit.get('placement_stop_review') or {}
    permission = opening_permission(stage, index, grounder.handoff, placement)
    motion = compiled.get('compiled_motion') or {}
    if (permission is None or not result.get('converged') or result.get('continuation_interruption')
            or result.get('stop_evidence') or not motion.get('artifact_id')
            or result.get('compiled_motion_id') != motion['artifact_id']):
        return None
    state = grounder.hub.robot.state()
    if source_state(state) != source_state(result.get('state') or {}):
        return None
    goal = audit.get('nominal_compiled_pose') or audit['compiled_pose']
    actual_rotation = Rotation.from_quat(state['quaternion_xyzw'])
    requested_rotation = Rotation.from_quat(goal['quaternion_xyzw'])
    if (actual_rotation * requested_rotation.inv()).magnitude() > ROTATION_TOLERANCE_RAD:
        return None
    geometry = opening_geometry(grounder, clearance, state, stage['cloud_views'][index], audit, permission)
    if geometry is None:
        return None
    height, rim, matched, scene = geometry
    anchor = np.asarray(placement['anchor'])
    intended = body_at(clearance.carried_local, goal)
    actual = body_at(clearance.carried_local, state)
    intended_z = intended[:, 2]
    after_z = actual[:, 2]
    room = release_heights(intended_z.min(), intended_z.max(), anchor[2], height)
    if (room <= 0 or after_z.min() >= height - _CELL_M or after_z.min() <= anchor[2]
            or after_z.min() > intended_z.min() + room
            or not enclosed_footprints(rim, matched, anchor, intended, actual)
            or obstructed_drop(scene.points, actual[ConvexHull(actual).vertices], after_z.min() - intended_z.min())
            or not scene.check_q(state['q'])['observed_clearance_passed']):
        return None
    return {'destination_id': permission['destination_id'], 'source_step': state['step'],
            'rim_world_z_m': height, 'bottom_below_rim_m': float(height - after_z.min()),
            'reference': placement['reference'], 'current_rim_matches': len(matched),
            'status': 'inside_original_release_opening'}
