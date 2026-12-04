"""Pre-dispatch repair of free moves and supported placements in detour mode."""
from itertools import product, zip_longest
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .kinematics import IKError
from .motion_record import source_state


MAX_ADDED_WAYPOINTS = 3
MAX_POSITION_SLACK_M = .030
MAX_ROTATION_SLACK_DEG = 8.
START_LIFT_BUDGET_S = 1.
DEFAULT_STANDOFF_TRANSLATION_M = .020


def is_free_standoff(stage, index):
    """Recognize a high standoff or a first waypoint well outside the next contact point."""
    locations = stage['locations']
    here = locations[index]
    if here.get('waypoint_index') != 0 or index + 1 == len(locations):
        return False
    if locations[index + 1].get('semantic_step_index') != here['semantic_step_index']:
        return False
    current, following = stage['selections'][index:index + 2]
    if (current['anchor']['kind'] not in ('cloud_point', 'image_point')
            or current['anchor'] != following['anchor'] or current['reference'] != following['reference']
            or current['offset_frame'] != 'world' or following['offset_frame'] != 'world'):
        return False
    start, end = np.asarray(current['offset_m']), np.asarray(following['offset_m'])
    if current['reference'] in ('held_bottom', 'held_center'):
        return bool(start[2] >= .035 and start[2] - end[2] >= .025)
    return bool(current['reference'] in ('pad_0', 'pad_1', 'pad_midpoint')
                and np.linalg.norm(end) <= .020 and np.linalg.norm(start) - np.linalg.norm(end) >= .035)


def endpoint_slack_for(stage, index):
    step = stage['plan']['steps'][index]
    locations = stage['locations']
    point = locations[index]['waypoint_index']
    final = (index + 1 == len(locations)
             or locations[index]['semantic_step_index'] != locations[index + 1]['semantic_step_index'])
    for entry in step.get('endpoint_slack', []):
        if entry['waypoint_index'] == point and (entry['max_position_m'] or entry.get('max_rotation_deg')):
            return entry if final else {key: value for key, value in entry.items() if key != 'prefer'}
    return None


def default_landing_slack(step, waypoint_index):
    """Only measured placements may move laterally when no bound was supplied."""
    if any(item['waypoint_index'] == waypoint_index for item in step.get('endpoint_slack', ())):
        return None
    return {'waypoint_index': waypoint_index, 'max_position_m': MAX_POSITION_SLACK_M,
            'max_rotation_deg': 0., 'lateral_only': True}


def standoff_repair_policy(stage, index):
    """Default translation only for a recognizable noncontact approach point."""
    step = stage['plan']['steps'][index]
    if ('linear_push' in step or step.get('allow_local_detour') is False
            or not is_free_standoff(stage, index)):
        return None
    # An explicit zero is a fixed waypoint, not a request for defaults.
    point = stage['locations'][index]['waypoint_index']
    if any(entry['waypoint_index'] == point for entry in step.get('endpoint_slack', ())):
        return {'slack': endpoint_slack_for(stage, index), 'default_translation': False}
    return {'slack': {'waypoint_index': point, 'max_position_m': DEFAULT_STANDOFF_TRANSLATION_M,
                      'max_rotation_deg': 0.}, 'default_translation': True}


def remaining_insertions(stage, index):
    move = stage['locations'][index]['semantic_step_index']
    used = 0
    for item in stage.get('execution_receipts', []):
        if item.get('location', {}).get('semantic_step_index') != move:
            continue
        result = item.get('result', {})
        for attempt in result.get('motion_attempts') or [result]:
            used += len(attempt.get('local_transit_detour', {}).get('inserted_waypoints', []))
    return max(0, MAX_ADDED_WAYPOINTS - used)


def _command_samples(commands):
    distance = np.r_[0., np.cumsum(np.max(np.abs(np.diff(commands, axis=0)), axis=1))]
    if distance[-1] > 2.0:
        return None
    indices = np.unique(np.r_[np.searchsorted(distance, np.arange(0., distance[-1], .025)), len(commands) - 1])
    if np.max(np.diff(distance[indices]), initial=0.) > .050:
        return None
    return [int(i) for i in indices if i not in (0, len(commands) - 1)]


def _check_route(clearance, motion, deadline, support_contact=None, *, all_commands=False):
    commands = np.vstack([motion['source_state']['q'], motion['trajectory']])
    intermediate = range(1, len(commands) - 1) if all_commands else _command_samples(commands)
    travel = None
    dense_fallback = False
    if intermediate is None:
        travel = np.max(np.abs(np.diff(commands, axis=0)), axis=1)
        if np.max(travel, initial=0.) <= .050:
            # A long route can still have densely spaced sealed commands.
            # Check each one within the same wall-clock budget.
            intermediate = range(1, len(commands) - 1)
            dense_fallback = True
    sampling = {'sampling': 'full_commands_after_sampling_limit'} if dense_fallback else {}
    indices = [0, len(commands) - 1, *(intermediate or [])]
    last_approach = None
    if support_contact and support_contact['contact_expected']:
        if travel is None:
            travel = np.max(np.abs(np.diff(commands, axis=0)), axis=1)
        last_approach = np.r_[np.cumsum(travel[::-1])[::-1], 0.] <= .12
    for number, index in enumerate(indices, 1):
        if perf_counter() >= deadline:
            return {'status': 'time_budget', 'checked_configurations': number - 1, **sampling}
        contact = support_contact if index and last_approach is not None and last_approach[index] else None
        result = (clearance.check_q(commands[index], support_contact=contact) if contact
                  else clearance.check_q(commands[index]))
        if not result['observed_clearance_passed']:
            return {'status': 'overlap', 'command_index': index, 'checked_configurations': number,
                'fixed_endpoint': index in (0, len(commands) - 1),
                'eef_world_m': clearance.ik.fk(commands[index])[0].tolist(), 'evidence': result, **sampling}
    return {'status': 'sampling_limit' if intermediate is None else 'no_overlap_at_samples',
        'checked_configurations': len(indices), **sampling}


def _check_separating_translation(clearance, motion, deadline):
    """Check an unchanged straight move out of existing proxy-only overlap."""
    state = motion['source_state']
    rotation = Rotation.from_quat(state['quaternion_xyzw'])
    start = np.asarray(state['position'])
    goal = motion['planned']['waypoints'][-1]
    shift = np.asarray(goal['position']) - start
    if (len(motion['planned']['waypoints']) != 1 or np.linalg.norm(shift) < .005
            or (rotation.inv() * Rotation.from_quat(goal['quaternion_xyzw'])).magnitude() > np.deg2rad(1.)):
        return {'status': 'not_a_straight_translation'}
    direction = shift / np.linalg.norm(shift)
    previous = None
    baseline_count = 0
    peak_progress = 0.
    first_clear = None
    # The same immutable scene is used throughout. Only its existing proxy
    # occupants may remain while penetration decreases. Robot and measured
    # carried-surface overlap checks are still applied to every command.
    for index, q in enumerate([state['q'], *motion['trajectory']]):
        if perf_counter() >= deadline:
            return {'status': 'time_budget', 'checked_configurations': index}
        position, axes = clearance.ik.fk(q)
        travelled = position - start
        progress = travelled @ direction
        if (progress < peak_progress - .001 or np.linalg.norm(travelled - progress * direction) > .002
                or (rotation.inv() * Rotation.from_matrix(axes)).magnitude() > np.deg2rad(1.)):
            return {'status': 'non_separating_motion', 'command_index': index}
        peak_progress = max(peak_progress, progress)
        result = clearance.check_q(q, describe_carried_proxy=True)
        occupants = result.get('carried_proxy_occupancy')
        if occupants is None:
            return {'status': 'measured_geometry_overlap', 'command_index': index, 'evidence': result}
        if previous is None:
            if not occupants:
                return {'status': 'initial_proxy_overlap_unavailable'}
            baseline_count = len(occupants)
        elif any(point not in previous or depth > previous[point] + .001 for point, depth in occupants.items()):
            return {'status': 'new_or_deeper_proxy_overlap', 'command_index': index}
        previous = {point: min(depth, previous.get(point, depth) if previous is not None else depth)
                    for point, depth in occupants.items()}
        if not occupants and first_clear is None:
            first_clear = index
    if previous:
        return {'status': 'proxy_overlap_persists_at_goal'}
    return {'status': 'separating_proxy_overlap', 'checked_configurations': index + 1,
            'source_proxy_points': baseline_count, 'first_clear_command_index': first_clear}


def _visible_free_points(points, frames):
    """Require native depth rays to see beyond each inserted EEF position."""
    points = np.asarray(points)
    supported = np.zeros(len(points), dtype=bool)
    for frame in frames:
        transform = frame['world_from_camera']
        local = (points - transform[:3, 3]) @ transform[:3, :3]
        projected = local @ frame['K'].T
        depth = frame['depth_m']
        height, width = depth.shape
        indices = np.flatnonzero(local[:, 2] > .04)
        uv = np.rint(projected[indices, :2] / projected[indices, 2, None]).astype(int)
        valid = ((uv[:, 0] > 0) & (uv[:, 0] < width - 1) & (uv[:, 1] > 0) & (uv[:, 1] < height - 1))
        x, y = uv[valid].T
        measured = depth[y[:, None] + [0, -1, 1, 0, 0], x[:, None] + [0, 0, 0, -1, 1]]
        supported[indices[valid]] |= np.sum(
            np.isfinite(measured) & (measured > local[indices[valid], 2, None] + .010), axis=1) >= 3
    return bool(supported.all())


def _detour_waypoints(state, goal, obstruction, *, placement=False):
    start, end = np.asarray(state['position']), np.asarray(goal['position'])
    delta = end - start
    length = np.linalg.norm(delta)
    stalled = obstruction.get('status') == 'physical_stall'
    if length < (.003 if stalled else .035):
        return
    along = delta / length
    # Use the obstacle witness to propose an outward shift; keep generic
    # transverse directions for cases where that projection is degenerate.
    away = _away_from_overlap(obstruction)
    up = np.array([0., 0., 1.])
    side = np.cross(along, up)
    seeds = [away, up, side, -side]
    if np.linalg.norm(side) < .1:
        seeds.extend((np.array([1., 0., 0.]), np.array([-1., 0., 0.]),
                      np.array([0., 1., 0.]), np.array([0., -1., 0.])))
    rotations = Slerp([0., 1.], Rotation.from_quat([state['quaternion_xyzw'], goal['quaternion_xyzw']]))
    directions = []
    for seed in seeds:
        direction = seed - along * (seed @ along)
        span = np.linalg.norm(direction)
        if span < .005:
            continue
        direction /= span
        if any(direction @ old > .95 for old in directions):
            continue
        directions.append(direction)
    # Try short repairs first, reserving candidates for a tapered detour.
    phase = .45
    if obstruction.get('status') == 'overlap' and not obstruction['fixed_endpoint']:
        phase = float(np.clip((np.asarray(obstruction['eef_world_m']) - start) @ along / length, .22, .78))
        if placement and np.linalg.norm(away[:2]) > .005:
            # Get laterally clear before descending, while keeping the
            # interpolated height and the original supported endpoint.
            heading = np.round(np.arctan2(away[1], away[0]) / (np.pi / 4)) * (np.pi / 4)
            lateral = .025 * np.array([np.cos(heading), np.sin(heading), 0.])
            early = min(.25, phase)
            yield [{'position': (start + early * delta + lateral).tolist(),
                    'quaternion_xyzw': rotations(early).as_quat().tolist()}]
    for fraction, weights in (([phase], [1.]), ([.22, .78], [1., 1.]),
                              ([.18, .50, .82], [.7, 1., .7])):
        for direction in directions if len(fraction) == 1 else directions[:2]:
            bounds = (.012, .022) if stalled else (.030, .085)
            shift = np.clip(.35 * length, *bounds) * direction
            positions = start + np.asarray(fraction)[:, None] * delta + np.asarray(weights)[:, None] * shift
            inserted = [{'position': p.tolist(), 'quaternion_xyzw': q.tolist()}
                        for p, q in zip(positions, rotations(fraction).as_quat())]
            yield inserted


def _away_from_overlap(obstruction):
    evidence = obstruction.get('evidence', {})
    witness = evidence.get('example_world_xyz_m', [])
    if not witness:
        witness = [p['observed_obstacle_world_xyz_m']
                   for p in evidence.get('near_point_witnesses', [])]
    return np.asarray(obstruction['eef_world_m']) - np.mean(witness, axis=0) if witness else np.zeros(3)


def _start_lift_waypoint(state, goal):
    """Clear the space above an open gripper before combining travel and a large turn."""
    if state['gripper_command'] != -1.:
        return None
    start = np.asarray(state['position'])
    delta = np.asarray(goal['position']) - start
    if np.linalg.norm(delta[:2]) < .10:
        return None
    start_rotation, goal_rotation = Rotation.from_quat([state['quaternion_xyzw'], goal['quaternion_xyzw']])
    if (goal_rotation * start_rotation.inv()).magnitude() < np.pi / 6:
        return None
    rise = np.clip(.35 * np.linalg.norm(delta), .04, .12)
    return {'position': (start + [0., 0., rise]).tolist(), 'quaternion_xyzw': state['quaternion_xyzw']}


def _nearby_goals(goal, obstruction, slack, *, placement=False):
    away = _away_from_overlap(obstruction)
    norm = np.linalg.norm(away)
    shift = min(MAX_POSITION_SLACK_M, slack['max_position_m'])
    angle = min(MAX_ROTATION_SLACK_DEG, slack.get('max_rotation_deg', 0.))
    rotation = Rotation.from_quat(goal['quaternion_xyzw'])
    separation = obstruction.get('evidence', {}).get('separation_direction_world')
    directions = [np.asarray(separation)] if separation is not None else []
    if norm > .001 and not any(away @ old / norm > .99 for old in directions):
        directions.append(away / norm)
    if placement or not directions:
        for direction in ([0., 0., 1.], [1., 0., 0.], [-1., 0., 0.],
                          [0., 1., 0.], [0., -1., 0.], [0., 0., -1.]):
            if not any(direction @ old > .99 for old in directions):
                directions.append(np.asarray(direction))
    else:
        # A diagonal correction can clear one face and move farther into
        # another. Also try its strongest components independently.
        primary = directions[0]
        for axis in np.argsort(-np.abs(primary))[:2]:
            if abs(primary[axis]) < .1:
                continue
            axis_direction = np.eye(3)[axis] * np.sign(primary[axis])
            if not any(axis_direction @ old > .99 for old in directions):
                directions.append(axis_direction)
    if slack.get('lateral_only'):
        lateral = []
        for direction in directions:
            xy = np.asarray(direction) * [1., 1., 0.]
            length = np.linalg.norm(xy)
            if length > .001 and not any(xy @ old / length > .99 for old in lateral):
                lateral.append(xy / length)
        directions = lateral
    translations, rotations = [], []
    for scale in (.5, 1.):
        if shift > 0.:
            for direction in directions:
                translations.append({**goal, 'position': (np.asarray(goal['position']) + direction * shift * scale).tolist()})
        if angle > 0.:
            for sign in (1., -1.):
                for axis in ('x', 'y', 'z'):
                    turn = Rotation.from_euler(axis, sign * angle * scale, degrees=True)
                    rotations.append({**goal, 'quaternion_xyzw': (rotation * turn).as_quat().tolist()})
    if slack.get('prefer') == 'rotation':
        return (*rotations, *translations)
    if slack.get('prefer') == 'xyz':
        return (*translations, *rotations)
    return tuple(pose for pair in zip_longest(translations, rotations) for pose in pair if pose is not None)


def _alternate_translations(goal, max_shift):
    position = np.asarray(goal['position'])
    for scale in (.5, 1.):
        for direction in product((-1., 0., 1.), repeat=3):
            length = np.linalg.norm(direction)
            if length:
                delta = np.asarray(direction) * (scale * max_shift / length)
                yield {**goal, 'position': (position + delta).tolist()}


def _placement_shifts(goal, actual, max_shift):
    position = np.asarray(goal['position'])
    directions = sorted((np.array([x, y, 0.]) / np.hypot(x, y)
                         for x, y in product((-1., 0., 1.), repeat=2) if x or y),
                        key=lambda direction: float(direction @ (position - actual)))
    for scale in (.5, 1.):
        for direction in directions:
            yield {**goal, 'position': (position + scale * max_shift * direction).tolist()}


def _compile_candidate(executor, source, motion, inserted, goal, deadline, release_steps, *,
                       stopped_move=False, ik_budget_s=.50):
    options = ({key: motion[key] for key in ('settle_steps', 'position_tolerance_m')} if motion else {})
    if stopped_move:
        options['settle_steps'] = 8
    try:
        with executor.ik.limit_search(timeout_s=max(.001, min(ik_budget_s, deadline - perf_counter()))):
            candidate = executor.prepare_motion([*inserted, goal], **options)
    except (IKError, ValueError) as exc:
        return None, {'status': 'ik_unavailable', 'reason': str(exc)}
    except RuntimeError as exc:
        if not str(exc).startswith('Insufficient episode budget'):
            raise
        return None, {'status': 'physical_budget_unavailable'}
    if candidate['source_state'] != source or candidate['planned']['waypoints'] != [*inserted, goal]:
        raise RuntimeError('Detour compilation changed the source state or selected goal')
    if motion and len(candidate['trajectory']) > len(motion['trajectory']) + 120:
        return None, {'status': 'extra_step_budget'}
    if release_steps and len(candidate['trajectory']) + candidate['settle_steps'] + release_steps > (
            executor.robot.max_steps - source['step']):
        return None, {'status': 'physical_budget_unavailable'}
    return candidate, None


def _closed_approach_route(executor, clearance, state, goal, deadline):
    """Propose one waypoint from reachable endpoint configurations."""
    ik = executor.ik
    start = np.array(state['q'])
    span = ik.upper - ik.lower
    seeds = [start, (ik.lower + ik.upper) / 2]
    for joint in (0, 2, 4):
        for sign in (1., -1.):
            seed = start.copy()
            seed[joint] += sign * .20 * span[joint]
            seeds.append(np.clip(seed, ik.lower, ik.upper))
    attempts, tested = [], []
    for seed in seeds:
        remaining = deadline - perf_counter()
        if remaining <= 0.:
            break
        try:
            with ik.limit_search(timeout_s=min(.12, remaining)):
                end = ik.solve(goal['position'], goal['quaternion_xyzw'], seed).q
        except IKError:
            attempts.append({'status': 'endpoint_ik_unavailable'})
            continue
        if any(np.linalg.norm(end - old) < .10 for old in tested):
            continue
        tested.append(end)
        clearance.set_state(state)
        if not clearance.check_q(end)['observed_clearance_passed']:
            attempts.append({'status': 'endpoint_overlap'})
            continue
        position, rotation = ik.fk((start + end) / 2)
        via = {'position': position.tolist(), 'quaternion_xyzw': Rotation.from_matrix(rotation).as_quat().tolist()}
        if not _visible_free_points([via['position']], clearance.source_frames):
            attempts.append({'status': 'free_space_unobserved', 'waypoint': via})
            continue
        if perf_counter() >= deadline:
            break
        candidate, outcome = _compile_candidate(executor, state, None, [via], goal, deadline, 0, ik_budget_s=.90)
        if candidate is not None:
            clearance.set_state(state)
            outcome = _check_route(clearance, candidate, deadline, all_commands=True)
        attempts.append({**outcome, 'waypoint': via})
        if outcome['status'] == 'no_overlap_at_samples':
            return candidate, attempts
    return None, attempts


def repair_transit(executor, clearance, motion, *, slack=None, budget_s=1.50,
                   goal=None, source=None, ik_error=None, max_insertions=MAX_ADDED_WAYPOINTS, placement=None,
                   grasp_preview=None, grasp_entry=None, stopped_move=False, require_detour=False, carry_history=None,
                   configuration_close=False, configuration_close_evidence=None, on_carry_review=None,
                   placement_support_geometry=None, stalled_placement_shift_m=0., fixed_goal=False):
    """Return the original or another sealed command sequence plus its audit."""
    start = perf_counter()
    state = motion['source_state'] if motion is not None else source_state(source)
    goal = motion['planned']['waypoints'][-1] if motion is not None else goal
    audit = {'original_artifact_id': motion['artifact_id'] if motion else None, 'original_goal': goal,
        'status': 'current_geometry_unavailable',
        'scope': 'Bounded sampled check against current observed surfaces. '
                 'Visibility and physical contact remain partial.'}
    if (clearance is None or clearance.tree is None or not len(clearance.points)
            or not clearance.source_reports or not clearance.source_frames
            or any(f['source_step'] != state['step'] for f in clearance.source_reports)
            or any(f['step'] != state['step'] for f in clearance.source_frames)):
        if grasp_entry is not None:
            audit['status'] = 'grasp_contact_path_unavailable'
        return motion, audit
    if grasp_entry is not None and state.get('gripper_command') != -1.:
        return motion, {**audit, 'status': 'grasp_contact_path_unavailable',
                        'reason': 'Paired contact requires the observed open gripper'}
    if state.get('gripper_command') != -1. and (
            clearance.carried_local is None or not getattr(clearance, 'carried_proxy', None)):
        if (configuration_close and configuration_close_evidence
                and configuration_close_evidence.get('source_step') == state['step']
                and motion is None and max_insertions
                and placement is None and grasp_preview is None and grasp_entry is None and not stopped_move
                and clearance.carried_local is None):
            try:
                clearance.set_state(state)
                candidate, attempts = _closed_approach_route(executor, clearance, state, goal, start + budget_s)
            finally:
                clearance.set_state(state)
            audit.update(configuration_close_evidence=configuration_close_evidence,
                         configuration_close_attempts=attempts, wall_s=perf_counter() - start)
            if candidate is not None:
                return candidate, {**audit, 'status': 'repaired', 'endpoint_adjusted': False,
                    'chosen_goal': goal, 'chosen_artifact_id': candidate['artifact_id'],
                    'inserted_waypoints': [attempts[-1]['waypoint']]}
        if configuration_close and motion is not None and clearance.carried_local is None:
            # A targetless close establishes the commanded grasp configuration, not empty fingers.
            # Arm overlap can block a free approach. Tool contact alone can be intentional.
            evidence = clearance.trajectory_overlap_evidence(state, motion['trajectory'])
            audit['robot_only_overlap_evidence'] = evidence
            if any(part.get('part_role') == 'arm' for part in evidence.get('parts_with_overlap', [])):
                return motion, {**audit, 'status': 'closed_configuration_overlap', 'wall_s': perf_counter() - start}
        return motion, {**audit, 'status': 'closed_gripper_without_supported_carry_volume'}
    deadline = start + budget_s
    if placement is not None:
        from .placement_repair import release_evidence

    support_cache = {}

    def support_for(endpoint, geometry=clearance):
        if placement is None or placement['reference'] is None:
            return None
        key = (id(geometry), tuple(endpoint['position']), tuple(endpoint['quaternion_xyzw']))
        if key in support_cache:
            return support_cache[key]
        diagnostic = {}
        support = release_evidence(geometry, endpoint, placement['anchor'], placement['max_release_gap_m'],
                                   diagnostic=diagnostic)
        if (support is None and geometry is clearance and placement_support_geometry is not None
                and diagnostic.get('status') in ('insufficient_support_samples', 'incomplete_support_coverage')):
            history = placement_support_geometry()
            if history is not geometry:
                historical_diagnostic = {}
                support = release_evidence(history, endpoint, placement['anchor'], placement['max_release_gap_m'],
                                           diagnostic=historical_diagnostic)
                audit['historical_support_candidate_count'] = audit.get('historical_support_candidate_count', 0) + 1
                diagnostic['history_recheck'] = historical_diagnostic
                if support is not None:
                    support = {**support, 'uses_corroborated_support': True}
        details = audit.setdefault('placement_support_diagnostics', {})
        code = diagnostic.get('status', 'unknown')
        details[code] = details.get(code, 0) + 1
        if 'history_recheck' in diagnostic:
            history_details = audit.setdefault('historical_support_diagnostics', {})
            code = diagnostic['history_recheck'].get('status', 'unknown')
            history_details[code] = history_details.get(code, 0) + 1
        support_cache[key] = support
        return support

    try:
        clearance.set_state(state)
        support = support_for(goal)
        nominal_contact_only = False
        direct = (_check_route(clearance, motion, deadline, support,
                               all_commands=stopped_move or grasp_entry is not None) if motion else
                  {'status': 'ik_unavailable', 'reason': ik_error, 'fixed_endpoint': True,
                   'eef_world_m': goal['position']})
        audit['original_route'] = direct
        if grasp_entry is not None:
            grasp, nominal = grasp_entry
            count = grasp.assess_configuration(nominal, motion['planned']['joint_target_final']) if motion else None
            direct['shared_gap_samples'] = count
            audit['actual_input_grasp_check'] = {'shared_gap_samples': count}
            if direct['status'] == 'no_overlap_at_samples' and count is not None:
                return motion, {**audit, 'status': direct['status'], 'wall_s': perf_counter() - start}
            candidate = None
            if direct.get('command_index') != 0:
                candidate, attempts = grasp.recompile_contact(executor, state, motion, goal, nominal, deadline)
                audit['grasp_entry_attempts'] = attempts
            if candidate is not None:
                chosen = attempts[-1]
                return candidate, {**audit, 'status': 'repaired', 'endpoint_adjusted': True,
                    'chosen_goal': chosen['goal'], 'chosen_artifact_id': candidate['artifact_id'],
                    'actual_input_grasp_check': {'shared_gap_samples': chosen['shared_gap_samples'],
                                                 'adjustment': chosen['adjustment']},
                    'wall_s': perf_counter() - start}
            return motion, {**audit, 'status': 'grasp_contact_path_unavailable' if motion else 'ik_unavailable',
                            'wall_s': perf_counter() - start}
        overlap = direct.get('evidence') or {}
        if (motion is not None and placement is not None and placement['reference'] is not None
                and support is None and not stopped_move and grasp_preview is None
                and (overlap.get('carried_convex_proxy_contains_obstacle')
                     or overlap.get('carried_observed_surface_near_obstacle'))
                and 'incomplete_support_coverage' in audit.get('placement_support_diagnostics', {})):
            contact_diagnostic = {}
            nominal_contact = release_evidence(clearance, goal, placement['anchor'],
                placement['max_release_gap_m'], diagnostic=contact_diagnostic, partial_contact=True)
            audit['nominal_contact_review'] = {'support': contact_diagnostic}
            if nominal_contact and nominal_contact['contact_expected']:
                reviewed = _check_route(clearance, motion, deadline, nominal_contact, all_commands=True)
                audit['nominal_contact_review']['route'] = reviewed
                if reviewed['status'] == 'no_overlap_at_samples':
                    # Only the measured contact band is exempt on the original route.
                    return motion, {**audit, 'status': reviewed['status'], 'wall_s': perf_counter() - start}
                if reviewed['status'] == 'overlap':
                    support = nominal_contact
                    nominal_contact_only = True
                    direct = reviewed
                    overlap = direct['evidence']
        if (motion is not None and direct.get('command_index') == 0
                and overlap.get('carried_convex_proxy_contains_obstacle') and placement is None
                and not require_detour and grasp_preview is None and grasp_entry is None
                and getattr(clearance, '_matched_carried', None) is not None):
            from .placement_pair import has_current_dual_depth
            if has_current_dual_depth(clearance, state):
                departure = _check_separating_translation(clearance, motion, deadline)
                audit['initial_carried_proxy_overlap_review'] = departure
                if departure['status'] == 'separating_proxy_overlap':
                    return motion, {**audit, 'status': departure['status'], 'wall_s': perf_counter() - start}
        if (motion is not None and carry_history is not None and not require_detour and grasp_preview is None
                and (overlap.get('carried_convex_proxy_contains_obstacle')
                     or overlap.get('carried_observed_surface_near_obstacle'))):
            recheck_start = perf_counter()
            candidate, review = clearance.recheck_carried_geometry(state, carry_history())
            audit['carried_geometry_recheck'] = review
            if candidate is not None:
                revised_support = support_for(goal, candidate)
                if placement is not None and placement['reference'] is not None and revised_support is None:
                    review['status'] = 'placement_support_unobserved_after_fit'
                else:
                    rechecked = _check_route(candidate, motion, recheck_start + 2., revised_support, all_commands=True)
                    review['route'] = rechecked
                    if rechecked['status'] == 'no_overlap_at_samples':
                        if revised_support and revised_support['contact_expected']:
                            audit['release_check'] = placement
                        review['status'] = 'original_motion_rechecked'
                        review['wall_s'] = perf_counter() - recheck_start
                        if on_carry_review is not None:
                            on_carry_review(candidate)
                        return motion, {**audit, 'status': rechecked['status'], 'wall_s': perf_counter() - start}
                    review['status'] = 'original_motion_still_unavailable'
                    if (placement is None and rechecked['status'] == 'overlap'
                            and rechecked['command_index'] != 0
                            and (slack or (max_insertions and not rechecked['fixed_endpoint']))):
                        # Use the independently supported scene for this search only.
                        clearance = candidate
                        direct = rechecked
                        overlap = direct['evidence']
                        review['used_for_detour_search'] = True
                        if on_carry_review is not None:
                            on_carry_review(candidate)
            review['wall_s'] = perf_counter() - recheck_start
            deadline += review['wall_s']
        if require_detour and direct['status'] == 'no_overlap_at_samples':
            direct = {'status': 'physical_stall', 'fixed_endpoint': False, 'eef_world_m': goal['position']}
        if grasp_preview is not None and direct['status'] == 'no_overlap_at_samples':
            follow = grasp_preview.preview(motion, deadline)
            audit['original_grasp_preview'] = follow
            if follow['status'] != 'supported':
                direct = {'status': 'grasp_followup_unavailable', 'fixed_endpoint': True,
                          'eef_world_m': goal['position']}
            else:
                audit['grasp_followup'] = follow
        if direct['status'] not in ('overlap', 'ik_unavailable', 'grasp_followup_unavailable', 'physical_stall'):
            if support and direct['status'] == 'no_overlap_at_samples' and support['contact_expected']:
                audit['release_check'] = placement
            status = ('nominal_screen_incomplete' if direct['status'] in ('time_budget', 'sampling_limit')
                      else direct['status'])
            return motion, {**audit, 'status': status, 'wall_s': perf_counter() - start}
        audit['status'] = ('ik_unavailable' if motion is None else 'fixed_endpoint_overlap'
            if direct['fixed_endpoint'] else 'no_supported_detour')
        if grasp_preview is not None and motion is not None:
            audit['status'] = 'no_supported_grasp_pair'
        audit['attempts'] = []
        audit['prefilter_rejections'] = {}
        if direct.get('command_index') == 0:
            return motion, {**audit, 'wall_s': perf_counter() - start}

        def screened(reason):
            counts = audit['prefilter_rejections']
            counts[reason] = counts.get(reason, 0) + 1
            return None, None

        def attempt(inserted, endpoint, limit, *, check_deadline=None, ik_budget_s=.50, screen_carry=False,
                    recheck_support_geometry=False):
            if len(inserted) > max_insertions:
                return screened('waypoint_limit')
            if perf_counter() >= limit:
                return screened('search_time_budget')
            points = [item['position'] for item in inserted]
            evidence = support if endpoint == goal else support_for(endpoint)
            if placement is not None and endpoint != goal and evidence is None:
                return screened('placement_support_unobserved')
            if endpoint['position'] != goal['position'] and not evidence:
                points.append(endpoint['position'])
            if points and not _visible_free_points(points, clearance.source_frames):
                return screened('free_space_unobserved')
            if screen_carry:
                rotation = Rotation.from_quat(endpoint['quaternion_xyzw']).as_matrix()
                if not clearance.check_carried_pose(np.asarray(endpoint['position']),
                                                    rotation)['observed_clearance_passed']:
                    return screened('carried_endpoint_overlap')
            if perf_counter() >= limit:
                return screened('search_time_budget')
            candidate, outcome = _compile_candidate(executor, state, motion, inserted, endpoint, limit,
                placement['release_steps'] if placement else 0, stopped_move=stopped_move, ik_budget_s=ik_budget_s)
            if candidate is not None:
                if stopped_move and len(candidate['trajectory']) + candidate['settle_steps'] > 40:
                    outcome = {'status': 'continuation_step_budget'}
                else:
                    route_geometry = (placement_support_geometry()
                        if recheck_support_geometry and evidence and evidence.get('uses_corroborated_support')
                        else clearance)
                    if route_geometry is not clearance:
                        route_geometry.set_state(state)
                    outcome = _check_route(route_geometry, candidate,
                        limit if check_deadline is None else check_deadline, evidence, all_commands=True)
            audit['attempts'].append({**outcome, 'goal': endpoint, 'inserted_waypoints': inserted})
            if screen_carry:
                audit['attempts'][-1]['strategy'] = 'visible_carry_translation'
            if outcome['status'] == 'no_overlap_at_samples':
                if grasp_preview is not None:
                    follow = grasp_preview.preview(candidate, deadline)
                    audit['attempts'][-1]['grasp_preview'] = follow
                    if follow['status'] != 'supported':
                        return None, outcome
                    audit['grasp_followup'] = follow
                audit.update(status='repaired', chosen_artifact_id=candidate['artifact_id'],
                    inserted_waypoints=inserted, chosen_goal=endpoint, endpoint_adjusted=endpoint != goal)
                if evidence and (endpoint != goal or (evidence['contact_expected'] and not nominal_contact_only)):
                    audit['release_check'] = placement
                return candidate, outcome
            return None, outcome

        routes = ([(goal, direct)] if motion is None or not direct['fixed_endpoint']
                  or direct['status'] == 'grasp_followup_unavailable' else [])
        if slack and direct['fixed_endpoint']:
            if motion and grasp_preview is None:
                audit['status'] = 'no_supported_detour'
            audit['endpoint_slack'] = slack
            endpoint_deadline = min(deadline, perf_counter() + .6 * budget_s)
            landing_rotation = (not stopped_move and placement is not None and placement['reference'] is not None
                                and slack['max_position_m'] > 0. and slack.get('max_rotation_deg', 0.) > 0.
                                and overlap.get('robot_geom_id') is not None)
            if landing_rotation:
                from .placement_pair import has_current_dual_depth, landing_away_from_overlap
                landing_rotation = has_current_dual_depth(clearance, state)
            for endpoint in _nearby_goals(goal, direct, slack, placement=placement is not None):
                # Once there is an endpoint worth reaching by a detour, reserve time for it.
                route_deadline = endpoint_deadline if routes else deadline
                candidate, outcome = attempt([], endpoint, endpoint_deadline, check_deadline=route_deadline)
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
                if outcome and outcome['status'] == 'overlap' and not outcome['fixed_endpoint']:
                    routes.append((endpoint, outcome))
                if (landing_rotation and endpoint['position'] == goal['position'] and outcome
                        and outcome['status'] == 'overlap' and outcome['fixed_endpoint']):
                    obstruction = outcome['evidence'].get('robot_geom_id')
                    if obstruction is None or obstruction == overlap['robot_geom_id']:
                        continue
                    witnesses = [item['evidence'] for item in reversed(audit['attempts'])
                        if item['status'] == 'overlap' and item['fixed_endpoint']
                        and item['evidence'].get('robot_geom_id') == obstruction]
                    combined = landing_away_from_overlap(goal, endpoint, clearance.carried_local, slack, witnesses)
                    if combined is None:
                        continue
                    combined_pose, adjustment = combined
                    candidate, result = attempt([], combined_pose, endpoint_deadline, check_deadline=route_deadline)
                    if result is not None:
                        audit['attempts'][-1].update(strategy='landing_turn_and_shift', **adjustment)
                    if candidate is not None:
                        return candidate, {**audit, 'wall_s': perf_counter() - start}
                    if result and result['status'] == 'overlap' and not result['fixed_endpoint']:
                        routes.append((combined_pose, result))
        remaining = 8
        original_detours = None
        if slack and direct['status'] == 'overlap' and not direct['fixed_endpoint']:
            audit['endpoint_slack'] = slack
            original_detours = _detour_waypoints(state, goal, direct, placement=placement is not None)
            # Keep the original endpoint first. If one eligible detour does
            # not work, compare endpoints before spending all remaining time
            # on routes to the same pose.
            for inserted in original_detours:
                candidate, outcome = attempt(inserted, goal, deadline)
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
                if outcome is not None:
                    remaining -= 1
                    break
                if perf_counter() >= deadline:
                    break
            endpoint_trials = 0
            for endpoint in _nearby_goals(goal, direct, slack, placement=placement is not None):
                if endpoint_trials >= 2 or perf_counter() >= deadline:
                    break
                candidate, outcome = attempt([], endpoint, deadline)
                endpoint_trials += outcome is not None
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
                if outcome and outcome['status'] == 'overlap' and not outcome['fixed_endpoint']:
                    routes.insert(0, (endpoint, outcome))
        for endpoint, obstruction in routes:
            proposals = (original_detours if endpoint is goal and original_detours is not None
                         else _detour_waypoints(state, endpoint, obstruction, placement=placement is not None))
            for inserted in proposals:
                if remaining == 0 or perf_counter() >= deadline:
                    break
                candidate, outcome = attempt(inserted, endpoint, deadline)
                remaining -= outcome is not None
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
        if (stalled_placement_shift_m > 0. and direct['status'] == 'physical_stall'
                and placement is not None and placement['reference'] is not None):
            shift = min(stalled_placement_shift_m, MAX_POSITION_SLACK_M)
            audit['stalled_placement_shift_limit_m'] = shift
            for endpoint in _placement_shifts(goal, state['position'], shift):
                if perf_counter() >= deadline:
                    break
                candidate, outcome = attempt([], endpoint, deadline, ik_budget_s=.25, recheck_support_geometry=True)
                if outcome is not None:
                    audit['attempts'][-1]['strategy'] = 'stalled_placement_lateral_shift'
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
        # A single witness can point away from one face and toward another.
        # Sample other visible translations when the held object itself hit at the endpoint.
        if (slack and slack['max_position_m'] > 0. and placement is None and not stopped_move
                and grasp_preview is None and direct['status'] == 'overlap' and direct['fixed_endpoint']
                and (overlap.get('carried_convex_proxy_contains_obstacle')
                     or overlap.get('carried_observed_surface_near_obstacle'))):
            tried = {tuple(item['goal']['position']) for item in audit['attempts']
                     if not item['inserted_waypoints'] and item['goal']['quaternion_xyzw'] == goal['quaternion_xyzw']}
            for endpoint in _alternate_translations(goal, min(MAX_POSITION_SLACK_M, slack['max_position_m'])):
                if remaining == 0 or perf_counter() >= deadline:
                    break
                if tuple(endpoint['position']) in tried:
                    continue
                candidate, outcome = attempt([], endpoint, deadline, screen_carry=True)
                remaining -= outcome is not None
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
        if (max_insertions and motion is not None and placement is None and grasp_preview is None
                and not stopped_move and direct['status'] == 'overlap' and not direct['fixed_endpoint']):
            lift = _start_lift_waypoint(state, goal)
            if lift is not None:
                # Keep the normal search first so already working routes retain their timing and commands.
                candidate, outcome = attempt([lift], goal, perf_counter() + START_LIFT_BUDGET_S, ik_budget_s=.88)
                if outcome is not None:
                    audit['attempts'][-1]['strategy'] = 'lift_before_turn'
                if candidate is not None:
                    return candidate, {**audit, 'wall_s': perf_counter() - start}
        if (not stopped_move and not fixed_goal and getattr(grasp_preview, 'roll_axis', None) is not None
                and len(grasp_preview.points) >= 3 and state.get('gripper_command') == -1.):
            roll_start = perf_counter()
            chosen, follow, attempts = grasp_preview.try_paired_roll(
                executor, state, motion, goal, roll_start + min(budget_s, 2.4))
            audit['paired_roll_wall_s'] = perf_counter() - roll_start
            audit['paired_roll_attempts'] = attempts
            if chosen is not None:
                return chosen, {**audit, 'status': 'repaired', 'chosen_artifact_id': chosen['artifact_id'],
                    'chosen_goal': chosen['planned']['waypoints'][-1], 'endpoint_adjusted': True,
                    'grasp_followup': follow, 'wall_s': perf_counter() - start}
        return motion, {**audit, 'wall_s': perf_counter() - start}
    finally:
        clearance.set_state(state)
