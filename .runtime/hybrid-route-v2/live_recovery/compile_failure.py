"""Exact zero-dispatch IK compilation boundary; never a synthetic motion result.

Pure validation/context below requires the original saved execution observation.
Step equality alone does not establish unchanged q or a valid frozen binding.
"""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from child_stage import full_pose, motion_source, public
from goal_pose import _compare
from sketchik.motion_record import record_digest, source_state


IK_ERRORS = ('No IK solution within 0.5mm / 0.5deg:',
    'Measured seed is outside joint limits', 'Discontinuous IK branch;',
    'Requested segment exceeds first-version planning bound',
    'Cartesian refinement exceeds the planning bound',
    'Bounded IK search exhausted its time budget',
    'Bounded alternative-seed IK search exhausted its time budget',
    'Bounded T1 Cartesian refinement exhausted its time budget',
    'T1 Cartesian refinement exhausted its 150-solve planning bound')


def failure_value(receipt):
    value = receipt.get('binding_failure')
    if isinstance(value, str):
        value = json.loads(value)
    if (not isinstance(value, dict) or value.get('failure_stage') not in ('ik_endpoint', 'ik_path')
            or value.get('executed') is not False):
        raise ValueError('Only an explicit zero-dispatch IK endpoint/path failure is eligible')
    error = value.get('error')
    if not isinstance(error, str) or not error.startswith(IK_ERRORS):
        raise ValueError('Unrecognized numerical IK error; format/state/permission failures are ineligible')
    if any(key in value for key in ('observed_route_rejection', 'contact_warning',
            'observed_clearance_passed', 'actual_motion', 'continuation_goal')):
        raise ValueError('Non-IK binding/contact evidence must return to A')
    return deepcopy(value)


def load_execution_observation(run, receipt):
    failure = failure_value(receipt)
    name = failure['compiled_from_selection']['execution_observation_id']
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Invalid original execution observation identity')
    root = (Path(run) / 'observations').resolve()
    path = (root / name / 'observation.json').resolve()
    if root not in path.parents:
        raise ValueError('Execution observation path escapes the current run')
    observation = json.loads(path.read_text())
    if observation.get('observation_id') != name:
        raise ValueError('Saved execution observation identity differs')
    return observation


def tier1_status(receipt, goal, step):
    """Only matching recorded same-goal numerical attempts count as T1 failure."""
    trace = deepcopy(receipt.get('recovery', []))
    pending, rejected = False, []
    for event in trace:
        if event.get('tier') != 'T1':
            continue
        if event.get('source_step') != step:
            raise ValueError('T1 record belongs to a different physical entrance')
        decision = event.get('decision')
        if decision == 'same_pose_IK_passed':
            raise ValueError('A recorded successful T1 compilation contradicts this failed compile boundary')
        if decision == 'retry_same_pose_IK':
            pending = event.get('absolute_goal_preserved') is True
            retry_failure = event.get('failure') or {}
            retry_pose = retry_failure.get('compiled_pose') or (retry_failure.get('compiled_from_selection') or {}).get('compiled_pose')
            if retry_pose is not None:
                _compare(retry_pose, goal)
        elif decision == 'same_pose_IK_rejected':
            failure = event.get('failure') or {}
            if failure.get('failure_stage') not in ('ik_endpoint', 'ik_path') or failure.get('executed') is not False:
                raise ValueError('T1 rejection is not a zero-dispatch numerical compilation failure')
            pose = failure.get('compiled_pose') or (failure.get('compiled_from_selection') or {}).get('compiled_pose')
            if pose is not None:
                _compare(pose, goal)
            if pending and pose is not None:
                rejected.append(deepcopy(event))
            pending = False
    return {'status': 'recorded_same_target_compile_rejected' if rejected else 'not_established_from_records',
        'same_target_numerical_rejections': rejected, 'original_recovery_records': public(trace),
        'additional_T1_attempted_by_this_adapter': False,
        'scope': 'Missing/unmatched evidence is not a claim that T1 was attempted or exhausted; no physics continuation was attempted for this target'}


def validate_compile_boundary(plan, stage, receipt, actual_state, observation):
    """Return explicit compile provenance or reject before any B/model/dispatch."""
    if (receipt.get('commands_completed') is not False or receipt.get('episode_ended')
            or receipt.get('remaining_suffix_executed') is not False or receipt.get('needs_observation')
            or receipt.get('binding_scope') == 'stage'):
        raise ValueError('A live, bound, unexecuted point and suffix are required')
    state = source_state(actual_state)
    motion_source(state)
    full_pose(state)
    if (type(state['step']) is not int or actual_state.get('done')
            or len(state['q']) != 7 or not np.isfinite(state['q']).all()
            or not state['finger_joint_names']
            or len(state['finger_joint_names']) != len(state['finger_joint_positions'])
            or not np.isfinite(state['finger_joint_positions']).all()
            or state['gripper_command'] not in (-1., 1.)):
        raise ValueError('Complete live finite measured robot state required')
    if (stage['semantic_plan'] != plan or stage.get('needs_observation')
            or receipt.get('source_step') != state['step']):
        raise ValueError('Parent plan/binding/actual source differs')
    steps = stage['plan']['steps']
    index = receipt.get('failed_step_index')
    if type(index) is not int or not 0 <= index < len(steps):
        raise ValueError('Exact expanded rejected point index required')
    for key in ('selections', 'conditions', 'locations', 'frozen_packets', 'cloud_views'):
        if len(stage[key]) != len(steps):
            raise ValueError('Incomplete frozen parent mapping: ' + key)
    for i, step in enumerate(steps):
        location = stage['locations'][i]
        semantic, point = location['semantic_step_index'], location['waypoint_index']
        if (type(semantic) is not int or not 0 <= semantic < len(plan['steps'])
                or type(point) is not int or point < 0 or 'grounding_source_step' not in location
                or step != plan['steps'][semantic]):
            raise ValueError('Frozen expanded action differs from original semantic expression')
    for semantic in {loc['semantic_step_index'] for loc in stage['locations']}:
        points = [loc['waypoint_index'] for loc in stage['locations'] if loc['semantic_step_index'] == semantic]
        if points != list(range(len(points))):
            raise ValueError('Original semantic waypoint indices are not contiguous')
    location = stage['locations'][index]
    if receipt.get('failed_location') != location or receipt.get('failed_step') != steps[index]:
        raise ValueError('Rejected point differs from the original frozen action/location')
    if steps[index]['primitive'] != 'move' or 'linear_push' in steps[index]:
        raise ValueError('Only ordinary move IK failures may use direct compile recovery')
    rows = receipt.get('steps', [])
    if [row.get('expanded_step_index') for row in rows] != list(range(index)):
        raise ValueError('Only the completed prefix may have execution receipts; rejected point has no result')
    for i, row in enumerate(rows):
        result = row.get('result') or {}
        if (row.get('completed') is not True or row.get('primitive') != steps[i]['primitive']
                or row.get('location') != stage['locations'][i] or row.get('recovery_failure')
                or row.get('episode_ended') or result.get('episode_ended')
                or (steps[i]['primitive'] in ('move', 'rotate_roll', 'rotate_pitch', 'rotate_yaw')
                    and result.get('converged') is not True)):
            raise ValueError('Earlier parent point is not proven complete')
    if rows:
        previous_state = rows[-1]['result'].get('state', rows[-1]['result'])
        if source_state(previous_state) != state:
            raise ValueError('Current measured q/state differs from the last completed prefix boundary')
    elif stage['source_step'] != state['step'] or plan['source_step'] != state['step']:
        raise ValueError('An empty executed prefix must retain its original sketch entrance')
    condition = stage['conditions'][index]
    if condition.get('kind', 'always') not in ('always', 'previous_motion_converged'):
        raise ValueError('Rejected-point prerequisite requires new semantic evidence')
    if condition.get('kind') == 'previous_motion_converged':
        prior = [row for row in rows if row['primitive'] in ('move', 'rotate_roll', 'rotate_pitch', 'rotate_yaw')]
        if not prior or prior[-1]['result'].get('converged') is not True:
            raise ValueError('Original convergence prerequisite is not proven')
    failure = failure_value(receipt)
    audit = failure['compiled_from_selection']
    if audit.get('binding') != stage['selections'][index] or audit.get('executed') is not False:
        raise ValueError('Rejected target is not tied to the exact original frozen selection')
    if audit.get('execution_source_step') != state['step']:
        raise ValueError('Binding was compiled at a different physical step')
    if (observation.get('observation_id') != audit.get('execution_observation_id')
            or observation.get('source_step') != state['step']
            or source_state(observation['state']) != state):
        raise ValueError('Saved original execution observation does not match current q/full state')
    goal = full_pose(audit['compiled_pose'])
    representations = [{'source': 'compiled_from_selection.compiled_pose', **_compare(goal, goal)}]
    for key in ('original_absolute_goal', 'compiled_pose'):
        if failure.get(key) is not None:
            representations.append({'source': key, **_compare(failure[key], goal)})
    return {'schema': 'sketchik.zero-dispatch-ik-boundary.v1', 'entry_kind': 'ik_compile_zero_dispatch',
        'parent_failed_expanded_index': index, 'parent_failed_location': deepcopy(location),
        'completed_parent_prefix_indices': list(range(index)),
        'original_remaining_expanded_indices': list(range(index, len(steps))),
        'undispatched_absolute_goal': goal, 'original_goal': goal,
        'actual_source_state': state, 'source_state_sha256': record_digest(state),
        'parent_receipt_sha256': record_digest(public(receipt)),
        'parent_frozen_stage_sha256': record_digest(public(stage)),
        'source_observation_sha256': record_digest(public(observation)),
        'source_observation_id': observation['observation_id'], 'failure': public(failure),
        'tier1': tier1_status(receipt, goal, state['step']),
        'goal_representation_equivalence': {'schema': 'sketchik.undispatched-compile-goal.v1',
            'authoritative_source': 'compiled_from_selection.compiled_pose',
            'representations': representations, 'goal_moved': False, 'was_dispatched': False}}


def compile_failure_context(plan, stage, receipt, state, handoff, observation):
    proof = validate_compile_boundary(plan, stage, receipt, state, observation)
    index = proof['parent_failed_expanded_index']
    rows = receipt['steps']
    previous_goal = None
    for row in reversed(rows):
        if row['primitive'] in ('move', 'rotate_roll', 'rotate_pitch', 'rotate_yaw'):
            value = row['result'].get('continuation_goal') or row.get('parameters', {})
            if 'position' in value and 'quaternion_xyzw' in value:
                previous_goal = full_pose(value)
            break
    return {'entry_kind': proof['entry_kind'], 'task': deepcopy(handoff.get('task')),
        'original_subtask': plan.get('subtask'),
        'complete_original_semantic_plan': public(plan),
        'original_object_definitions': [{key: deepcopy(obj[key]) for key in
            ('object_id', 'description', 'shape_motion', 'component_ids', 'interactions', 'required_surfaces')
            if key in obj} for obj in handoff.get('objects', [])],
        'original_constraints': {key: deepcopy(plan.get(key, [])) for key in
            ('hard_constraints', 'preferences', 'expected_effects', 'object_goals')},
        'complete_original_steps': [{'original_expanded_index': i, 'action': deepcopy(step),
            'original_location': deepcopy(stage['locations'][i]), 'selection': deepcopy(stage['selections'][i]),
            'condition': deepcopy(stage['conditions'][i]),
            'status': 'COMPLETED_PREFIX' if i < index else 'IK_COMPILE_REJECTED_NOT_DISPATCHED'
                if i == index else 'NOT_DISPATCHED'} for i, step in enumerate(stage['plan']['steps'])],
        'actual_robot_state': proof['actual_source_state'],
        'compile_rejection': {'original_expanded_index': index, 'failure': proof['failure'],
            'actions_dispatched_for_rejected_point': 0, 'motion_result': None,
            'scope': 'Numerical compilation failed before dispatch; no motion failure or physical cause inferred'},
        'undispatched_absolute_goal': proof['undispatched_absolute_goal'],
        'previous_completed_dispatched_goal': previous_goal, 'tier1': proof['tier1'],
        'parent_receipt_sha256': proof['parent_receipt_sha256'],
        'source_state_sha256': proof['source_state_sha256'], 'compile_boundary_proof': proof}
