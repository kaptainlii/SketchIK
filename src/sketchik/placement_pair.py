"""Bounded two-waypoint placement preview for the authorized detour path."""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import IKError, joint_trajectory
from .motion_record import source_state, validate_motion
from .observed_clearance import _convex_mesh_inside
from .perception import CAMERAS
from .placement_repair import release_evidence
from .transit_repair import _check_route, _visible_free_points

_DIRECTIONS = np.asarray(list(product((-1., 0., 1.), repeat=3)))
_DIRECTIONS = _DIRECTIONS[np.any(_DIRECTIONS != 0, axis=1)][::-1]
_DIRECTIONS /= np.linalg.norm(_DIRECTIONS, axis=1, keepdims=True)
_AXES = np.vstack((np.eye(3), -np.eye(3)))
_DIAGONAL_OFFSETS = np.sign(_DIRECTIONS[np.count_nonzero(_DIRECTIONS, axis=1) > 1]) / 2.


def has_current_dual_depth(clearance, state, *, observation_frames=None):
    frames = (getattr(clearance, 'source_frames', ()) if observation_frames is None else observation_frames)
    observed = {(frame.get('camera'), frame.get('step')) for frame in frames}
    return observed == {(camera, state['step']) for camera in CAMERAS}


def search_current_landing(executor, clearance, support_clearance, state, anchor, requested, reference_quaternion,
                           slack, placement, deadline):
    """Find a fresh supported landing inside the existing waypoint allowance."""
    admits = _palm_screen(clearance, state)
    attitude = Rotation.from_quat(reference_quaternion)

    def options():
        yield from _landing_options(clearance, attitude, requested, slack, admits, deadline)
        if slack.get('max_position_m', 0.) and perf_counter() < deadline:
            yield from _landing_options(clearance, attitude, requested, slack, admits, deadline, diagonal=True)

    attempts = []
    for _, position, rotation, adjustment in options():
        if perf_counter() >= deadline:
            break
        goal = {'position': position.tolist(), 'quaternion_xyzw': rotation.as_quat().tolist()}
        support = release_evidence(support_clearance, goal, anchor, placement['max_release_gap_m'])
        if support is None:
            continue
        remaining_time = deadline - perf_counter()
        if remaining_time <= 0.:
            break
        try:
            with executor.ik.limit_search(timeout_s=min(.4, remaining_time)):
                motion = executor.prepare_motion([goal])
        except IKError:
            continue
        except RuntimeError as error:
            if not str(error).startswith('Insufficient episode budget'):
                raise
            break
        reserved = len(motion['trajectory']) + motion['settle_steps'] + placement['release_steps']
        if reserved > executor.robot.max_steps - state['step']:
            continue
        validate_motion(motion, state, id(executor))
        check = _check_route(support_clearance, motion, deadline, support, all_commands=True)
        attempts.append({'adjustment': adjustment, **check})
        if check['status'] == 'no_overlap_at_samples':
            return motion, {'status': 'supported', 'chosen_goal': goal, 'adjustment': adjustment,
                            'support': support, 'route': check, 'attempts': attempts}
    return None, {'status': 'unavailable', 'attempts': attempts}


def _bottom_offset(rotation, held_local):
    oriented = rotation.apply(held_local)
    low, high = oriented.min(axis=0), oriented.max(axis=0)
    center = (low + high) / 2
    center[2] = low[2]
    return center


def rebound_landing(state, hold, requested_bottom, adjustment, slack, *, reference_quaternion=None):
    """Resolve the stored relative adjustment against a fresh closed-gripper pose."""
    initial = Rotation.from_quat(state['quaternion_xyzw'] if reference_quaternion is None else reference_quaternion)
    rotvec = np.asarray(adjustment['tool_rotvec_rad'])
    shift = np.asarray(adjustment['bottom_delta_world_m'])
    max_position = slack.get('max_position_m', 0.)
    max_turn = np.deg2rad(slack.get('max_rotation_deg', 0.))
    rotation = initial * Rotation.from_rotvec(rotvec)
    requested = np.asarray(requested_bottom)
    nominal = requested - _bottom_offset(initial, hold)
    position = requested + shift - _bottom_offset(rotation, hold)
    if (np.linalg.norm(rotvec) > max_turn + 1e-9
            or np.linalg.norm(shift) > max_position + 1e-9
            or np.linalg.norm(position - nominal) > max_position + 1e-9):
        return None
    return {'position': position.tolist(), 'quaternion_xyzw': rotation.as_quat().tolist()}


def landing_away_from_overlap(goal, turned, hold, slack, conflicts):
    """Try a supported bottom shift after a wrist turn exposes a different obstruction."""
    directions = [entry['separation_direction_world'] for entry in conflicts
                  if entry.get('separation_direction_world') is not None]
    if not directions:
        return None
    horizontal = np.asarray(directions[0])[:2]
    axis = int(np.argmax(np.abs(horizontal)))
    if abs(horizontal[axis]) < .25:
        return None
    shift = np.eye(3)[axis] * np.sign(horizontal[axis]) * (.5 * slack['max_position_m'])
    initial = Rotation.from_quat(goal['quaternion_xyzw'])
    rotvec = (initial.inv() * Rotation.from_quat(turned['quaternion_xyzw'])).as_rotvec()
    bottom = np.asarray(goal['position']) + _bottom_offset(initial, hold)
    adjustment = {'bottom_delta_world_m': shift.tolist(), 'tool_rotvec_rad': rotvec.tolist()}
    pose = rebound_landing(goal, hold, bottom, adjustment, slack)
    return (pose, adjustment) if pose is not None else None


def _palm_screen(clearance, state):
    """Reject goals whose rigid palm already overlaps measured geometry."""
    ik = clearance.ik
    clearance.set_state(state)
    origin, rotation = ik.fk(state['q'])
    geom = ik.model.geom('gripper0_right_hand_collision').id
    shape = next(x for x in clearance.shapes if x['index'] == geom)
    position = rotation.T @ (ik.data.geom_xpos[geom] - origin)
    axes = rotation.T @ ik.data.geom_xmat[geom].reshape(3, 3)

    def admits(endpoint, attitude):
        transform = attitude.as_matrix()
        center = endpoint + transform @ position
        frame = transform @ axes
        neighbors = clearance.tree.query_ball_point(center, shape['radius'] + clearance.margin_m)
        local = (clearance.points[neighbors] - center) @ frame
        return np.count_nonzero(_convex_mesh_inside(local, shape['equations'], clearance.margin_m)) < 3

    return admits


def _approach_options(position, attitude, held, slack):
    """Vary the wrist and the world-space held bottom within the same translation allowance."""
    radius = slack.get('max_position_m', 0.)
    max_angle = np.deg2rad(slack.get('max_rotation_deg', 0.))
    shifts = [np.zeros(3)]
    if radius:
        shifts.extend(radius * scale * direction for scale in (.5, 1.) for direction in _DIRECTIONS)
    for shift in shifts:
        yield position + shift, attitude, shift, np.zeros(3)

    if not max_angle:
        return
    bottom = _bottom_offset(attitude, held)
    for scale in (.5, 1.):
        for axis in _AXES:
            turn = scale * max_angle * axis
            rotation = attitude * Rotation.from_rotvec(turn)
            wrist_correction = bottom - _bottom_offset(rotation, held)
            for shift in shifts:
                wrist_shift = shift + wrist_correction
                if np.linalg.norm(wrist_shift) <= radius + 1e-9:
                    yield position + wrist_shift, rotation, shift, turn


def _landing_options(clearance, initial, requested_bottom, slack, admissible, deadline, *, diagonal=False):
    hold = clearance.carried_local
    initial_offset = _bottom_offset(initial, hold)
    requested = np.asarray(requested_bottom)
    max_shift = slack.get('max_position_m', 0.)
    max_angle = np.deg2rad(slack.get('max_rotation_deg', 0.))
    if diagonal:
        shifts = max_shift * _DIAGONAL_OFFSETS
    else:
        shifts = [np.zeros(3)]
        if max_shift:
            shifts.extend(scale * max_shift * axis for scale in (.5, 1.) for axis in _AXES)
    rotations = [np.zeros(3)]
    if max_angle:
        rotations.extend(scale * max_angle * axis for scale in (.5, 1.) for axis in _AXES)
    viable = []
    for turn in rotations:
        if perf_counter() >= deadline:
            break
        rotation = initial * Rotation.from_rotvec(turn)
        change = initial_offset - _bottom_offset(rotation, hold)
        for shift in shifts:
            distance = np.linalg.norm(shift + change)
            if distance > max_shift + 1e-9:
                continue
            position = requested - initial_offset + shift + change
            if not admissible(position, rotation):
                continue
            score = distance / (max_shift or 1.) + np.linalg.norm(turn) / (max_angle or 1.)
            adjustment = {'tool_rotvec_rad': turn.tolist(), 'bottom_delta_world_m': shift.tolist()}
            viable.append((score, position, rotation, adjustment))
    return sorted(viable, key=lambda row: row[0])


def preview_placement_pair(executor, clearance, support_clearance, nominal_approach, approach_slack,
                           support_anchor, requested_bottom, landing_slack, max_release_gap_m, *,
                           budget_s=1.5, release_steps=0, fixed_approach=None, landing_quaternion=None):
    """Return only a sealed approach and a non-executable landing hint."""
    started = perf_counter()
    deadline = started + budget_s
    state = source_state(executor.robot.state())
    hold = clearance.carried_local
    if (state['gripper_command'] != 1. or hold is None
            or support_clearance.carried_local is not hold or not has_current_dual_depth(clearance, state)):
        return None, {'status': 'pair_current_geometry_unavailable'}
    admits = _palm_screen(clearance, state)
    initial_position = np.asarray(nominal_approach['position'])
    attitude = Rotation.from_quat(nominal_approach['quaternion_xyzw'])
    approaches = _approach_options(initial_position, attitude, hold, approach_slack)
    if fixed_approach is not None:
        if fixed_approach['planned']['waypoints'][-1] != nominal_approach:
            raise ValueError('The fixed placement approach differs from the selected waypoint')
        approaches = [(initial_position, attitude, np.zeros(3), np.zeros(3))]
    authored_landing = Rotation.from_quat(landing_quaternion) if landing_quaternion is not None else None

    attempts = []
    screened = {'palm_overlap': 0, 'free_space_unobserved': 0}
    try:
        for position, orientation, bottom_shift, turn in approaches:
            if perf_counter() >= deadline:
                break
            if not admits(position, orientation):
                screened['palm_overlap'] += 1
                continue
            wrist_shift = position - initial_position
            if np.linalg.norm(wrist_shift) > 1e-9 and not _visible_free_points([position], clearance.source_frames):
                screened['free_space_unobserved'] += 1
                continue
            turned = bool(np.any(turn))
            row = {'approach_delta_world_m': wrist_shift.tolist(), 'approach_bottom_delta_world_m': bottom_shift.tolist(),
                   'approach_tool_rotvec_rad': turn.tolist()}
            attempts.append(row)
            pose = {'position': position.tolist(), 'quaternion_xyzw': orientation.as_quat().tolist()}
            motion = fixed_approach
            if motion is None:
                try:
                    with executor.ik.limit_search(timeout_s=max(.001, min(1.1, deadline - perf_counter()))):
                        motion = executor.prepare_motion([pose])
                except IKError:
                    row.update(status='approach_ik_unavailable')
                    continue
                except RuntimeError as error:
                    if not str(error).startswith('Insufficient episode budget'):
                        raise
                    row.update(status='physical_budget_unavailable')
                    continue
            validate_motion(motion, state, id(executor))
            support_clearance.set_state(state)
            first = _check_route(support_clearance, motion, deadline, all_commands=True)
            if first['status'] != 'no_overlap_at_samples':
                row.update(status='approach_' + first['status'], approach_check=first)
                continue
            q = motion['planned']['joint_target_final']
            pos, axes = executor.ik.fk(q)
            entry = {**state, 'q': q, 'position': pos.tolist(),
                     'quaternion_xyzw': Rotation.from_matrix(axes).as_quat().tolist()}
            support_clearance.set_state(entry)
            row.update(status='no_supported_landing')
            landing_reference = authored_landing
            if landing_reference is None and turned:
                landing_reference = attitude
            landing_attitude = (landing_reference if landing_reference is not None
                                else Rotation.from_quat(entry['quaternion_xyzw']))
            options = _landing_options(clearance, landing_attitude, requested_bottom, landing_slack, admits, deadline)
            for _, pos, rotation, adjustment in options:
                if perf_counter() >= deadline:
                    break
                goal = {'position': pos.tolist(), 'quaternion_xyzw': rotation.as_quat().tolist()}
                support = release_evidence(support_clearance, goal, support_anchor, max_release_gap_m)
                if support is None:
                    continue
                try:
                    with executor.ik.limit_search(timeout_s=max(.001, min(.4, deadline - perf_counter()))):
                        solutions = executor.ik.cartesian_path(q, pos, rotation.as_quat())
                except IKError:
                    continue
                trajectory = joint_trajectory(q, [sol.q for sol in solutions])
                planned_followup_steps = len(trajectory) + motion['settle_steps'] + release_steps
                physical_steps = len(motion['trajectory']) + motion['settle_steps'] + planned_followup_steps
                if physical_steps > executor.robot.max_steps - state['step']:
                    row.update(status='physical_budget_unavailable')
                    continue
                follow = _check_route(support_clearance, {'source_state': {'q': q}, 'trajectory': trajectory},
                                      deadline, support, all_commands=True)
                if follow['status'] == 'no_overlap_at_samples':
                    row.update(status='paired_route_found')
                    return motion, {'status': 'paired_route_found', 'attempts': attempts,
                                    'prefilter_rejections': screened,
                                    **({'landing_reference_quaternion_xyzw': landing_reference.as_quat().tolist()}
                                       if landing_reference is not None else {}),
                                    'landing_adjustment': adjustment, 'support': support,
                                    'sampled_approach': first, 'sampled_landing': follow,
                                    'planned_followup_steps': planned_followup_steps,
                                    'source_step': state['step'], 'wall_s': perf_counter() - started}
        return None, {'status': 'unsupported_pair', 'attempts': attempts, 'prefilter_rejections': screened,
                      'source_step': state['step'], 'wall_s': perf_counter() - started}
    finally:
        clearance.set_state(state)


def placement_pair_context(stage, index, hub, *, visible_hold, current_dual_depth=True):
    """Link eligible ends of a single move without adding a new sketch field."""
    from .placement_repair import placement_context
    from .transit_repair import endpoint_slack_for

    steps, locations, selections = (stage['plan']['steps'], stage['locations'], stage['selections'])
    here = locations[index]
    step, current = steps[index], selections[index]
    if (step['primitive'] != 'move' or current['reference'] != 'held_bottom'
            or current['offset_frame'] != 'world' or current['anchor']['kind'] != 'cloud_point'
            or current['anchor'].get('group_id', 0) == 0):
        return None
    if index + 1 < len(steps) and locations[index + 1]['semantic_step_index'] == here['semantic_step_index']:
        next_selection = selections[index + 1]
        orientation = next_selection['orientation']
        world_orientation = isinstance(orientation, dict) and (
            'rpy_world_rad' in orientation or {'finger_direction', 'closing_axis'} <= orientation.keys())
        if (not visible_hold or next_selection['anchor'] != current['anchor']
                or next_selection['reference'] != 'held_bottom'
                or next_selection['offset_frame'] != 'world' or (orientation != 'preserve' and not world_orientation)):
            return None
        release = placement_context(stage, index + 1, hub, visible_hold=True)
        approach_slack = endpoint_slack_for(stage, index)
        landing_slack = endpoint_slack_for(stage, index + 1)
        if release is not None and release['reference'] is not None and approach_slack and landing_slack:
            return {'phase': 'approach', 'next_selection': next_selection, 'release': release,
                    'approach_slack': approach_slack, 'landing_slack': landing_slack}
        return None

    previous = stage.get('execution_receipts', [])
    if not previous:
        return None
    preceding = previous[-1]
    result = preceding['result']
    detour = result.get('local_transit_detour') or {}
    pair = detour.get('placement_followup')
    previous_location = preceding.get('location') or {}
    if (not pair or previous_location.get('semantic_step_index') != here['semantic_step_index']
            or previous_location.get('waypoint_index') != here['waypoint_index'] - 1):
        return None
    release = placement_context(stage, index, hub, visible_hold=True)
    linked = (release is not None and release['reference'] is not None and result.get('converged') is True
              and preceding['source_step'] == hub.robot.steps
              and result.get('compiled_motion_id') == detour.get('chosen_artifact_id')
              and pair['held_reference'] == release['reference'] and pair['target_id'] == release['target_id']
              and pair['original_selection'] == current)
    if linked and not current_dual_depth:
        return {'phase': 'invalid_landing', 'reason': 'Paired landing needs both actual depth views at entry'}
    if not linked or not visible_hold:
        if pair.get('use_if_nominal_fails'):
            return None
        return {'phase': 'invalid_landing', 'reason': 'The planned landing pair changed at the actual entry'}
    return {'phase': 'landing', 'previous': pair, 'slack': endpoint_slack_for(stage, index) or {}}


def support_provenance(audit):
    keys = ('anchor_world_xyz_m', 'cloud_view_id', 'cloud_point_index', 'cloud_group_id')
    return {key: audit[key] for key in keys if key in audit}


def candidate_support(clearance, state, views, provenance):
    from .placement_support_history import corroborated_support_geometry

    view = next((view for view in views if view['view_id'] == provenance.get('cloud_view_id')), None)
    if view is None:
        return clearance, {'source_step': state['step'], 'samples_retained': 0}
    return corroborated_support_geometry(clearance, state, view, provenance)


def preview_placement_candidate(executor, clearance, pose, views, audit, context, *, fixed_approach=None):
    from .pose_binding import binding_quaternion

    state = executor.robot.state()
    proof = support_provenance(audit)
    support, state_evidence = candidate_support(clearance,state,views,proof)
    anchor = np.asarray(audit['anchor_world_xyz_m'])
    offset = np.asarray(context['next_selection']['offset_m'])
    landing_orientation = context['next_selection']['orientation']
    landing_quaternion = None if landing_orientation == 'preserve' else binding_quaternion(landing_orientation, state)
    gap = max(0., float(offset[2])) + context['landing_slack']['max_position_m'] + .005
    motion, pair = preview_placement_pair(executor, clearance, support, pose, context['approach_slack'],
                                     anchor, anchor+offset, context['landing_slack'], gap,
                                     release_steps=context['release']['release_steps'], fixed_approach=fixed_approach,
                                     landing_quaternion=landing_quaternion)
    pair['support_history'] = state_evidence
    if motion is not None:
        release = context['release']
        pair.update(held_reference=release['reference'], target_id=release['target_id'],
                    original_selection=context['next_selection'], support_provenance=proof)
    return motion, pair
