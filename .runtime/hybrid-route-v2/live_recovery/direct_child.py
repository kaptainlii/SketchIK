"""Seal Molmo's direct pose revisions without executing or prebinding a suffix.

Only original incomplete move points can be edited. The failed point uses the
absolute goal actually dispatched by its parent; future points remain symbolic
until their actual entrances. Intent remains a model proposal, not a program
certificate of contact, support, collision clearance or task success.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation
from sketchik.step_recovery import repeats_stalled_goal

from child_stage import (build_child_stage, child_contract, digest, full_pose,
                         _fresh_packet, public)


def _vector(value, name):
    if (not isinstance(value, list) or len(value) != 3 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError(name + ' requires three finite numeric components')
    return np.array(value, dtype=float)


def _directions(value):
    if not isinstance(value, dict) or set(value) != {'finger_direction', 'closing_axis'}:
        raise ValueError('Orientation requires preserve or complete world finger_direction/closing_axis')
    z = _vector(value['finger_direction'], 'finger_direction')
    x = _vector(value['closing_axis'], 'closing_axis')
    if min(float(np.max(np.abs(x))), float(np.max(np.abs(z)))) < 1e-8:
        raise ValueError('Orientation directions must be nonzero')
    x /= np.max(np.abs(x))
    z /= np.max(np.abs(z))
    x /= math.hypot(*x)
    z /= math.hypot(*z)
    if abs(float(np.dot(x, z))) > 1e-6:
        raise ValueError('Orientation directions must be orthogonal')
    return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))


def _edit_pose(value):
    if not isinstance(value, dict) or set(value) != {'offset_delta_m', 'orientation'}:
        raise ValueError('Each direct pose requires only offset_delta_m and orientation')
    _vector(value['offset_delta_m'], 'offset_delta_m')
    if value['orientation'] != 'preserve':
        _directions(value['orientation'])
    return deepcopy(value)


def _absolute(goal, edit):
    pose = full_pose(goal)
    pose['position'] = (np.array(pose['position']) + _vector(edit['offset_delta_m'], 'offset_delta_m')).tolist()
    if edit['orientation'] != 'preserve':
        pose['quaternion_xyzw'] = _directions(edit['orientation']).as_quat().tolist()
    return full_pose(pose)


def _symbolic(original, edit):
    if original.get('offset_frame') not in ('world', 'tool', 'opening'):
        raise ValueError('Unsupported original offset frame')
    selection = deepcopy(original)
    selection['offset_m'] = (_vector(original['offset_m'], 'original offset_m') +
                             _vector(edit['offset_delta_m'], 'offset_delta_m')).tolist()
    # A preserve edit leaves the original orientation expression intact,
    # including a full world direction pair or relative orientation.
    if edit['orientation'] != 'preserve':
        selection['orientation'] = deepcopy(edit['orientation'])
    return selection


def _execution_step(original):
    step = deepcopy(original)
    if step.get('primitive') == 'move':
        # These were program micro-repair permissions, not constraints on the
        # newly authorized model redraw. The parent keeps their original values.
        for key in ('endpoint_slack', 'grasp_pose_slack'):
            step.pop(key, None)
        # Omission enables opportunistic repair in the normal compiler. Freeze
        # the model's replacement route against a second automatic redraw.
        step['allow_local_detour'] = False
    return step


def _check_first_attempt(parent, failed_edit, actual_state):
    """Do not let a no-op via disguise retrying an already stagnant goal.

    Keep every proposed point unchanged. Only skip leading entrance-equivalent
    vias for this check, using the existing stagnant-target equivalence scale,
    not the much larger operation arrival tolerance. A different real approach
    may still return to the original goal after that approach is executed.
    """
    receipt = parent['parent_failure_receipt']
    row = receipt['steps'][-1]
    failure = deepcopy(row.get('recovery_failure') or {})
    failure.setdefault('failure_stage', 'motion')
    failure.setdefault('executed', True)
    failure.setdefault('original_absolute_goal', parent['original_goal'])
    failure.setdefault('actual_motion', deepcopy(row['result']))
    attempts = [_absolute(parent['original_goal'], edit) for edit in
                [*failed_edit['via'], failed_edit]]
    first = 0
    while first < len(attempts) - 1:
        pose = attempts[first]
        position_delta = np.linalg.norm(np.asarray(pose['position']) - actual_state['position'])
        rotation_delta = (Rotation.from_quat(pose['quaternion_xyzw']) *
                          Rotation.from_quat(actual_state['quaternion_xyzw']).inv()).magnitude()
        if position_delta > 1e-4 or rotation_delta > 1e-4:
            break
        first += 1
    if repeats_stalled_goal(failure, {'audit': {'compiled_pose': attempts[first]}}, actual_state):
        raise ValueError('Direct revision repeats the same stagnant absolute goal without a changed approach')


def _check_compile_first_attempt(parent, failed_edit, actual_state):
    """A rejected undispached goal cannot be retried behind no-op approach points."""
    attempts = [_absolute(parent['original_goal'], edit) for edit in
                [*failed_edit['via'], failed_edit]]
    first = 0
    while first < len(attempts) - 1:
        pose = attempts[first]
        distance = np.linalg.norm(np.asarray(pose['position']) - actual_state['position'])
        angle = (Rotation.from_quat(pose['quaternion_xyzw']) *
                 Rotation.from_quat(actual_state['quaternion_xyzw']).inv()).magnitude()
        if distance > 1e-4 or angle > 1e-4:
            break
        first += 1
    goal, pose = parent['original_goal'], attempts[first]
    distance = np.linalg.norm(np.asarray(pose['position']) - goal['position'])
    angle = (Rotation.from_quat(pose['quaternion_xyzw']) *
             Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude()
    if distance <= 1e-4 and angle <= 1e-4:
        raise ValueError('Direct compile revision repeats the same rejected goal without a new approach')


def _build(parent_plan, parent_stage, parent_receipt, actual_state, metadata, revision,
           *, compile_parent=None):
    if not isinstance(revision, dict) or set(revision) != {'decision', 'reason', 'edits'}:
        raise ValueError('Direct revision requires exactly decision, reason and edits')
    if revision['decision'] != 'revise':
        raise ValueError('Molmo deferred direct pose revision')
    if not isinstance(revision['reason'], str) or not revision['reason'].strip():
        raise ValueError('Molmo must explain its direct revision and original intent')
    edits = revision['edits']
    if not isinstance(edits, list) or not edits:
        raise ValueError('At least the failed move must be edited')
    if parent_receipt.get('commands_completed') or parent_receipt.get('episode_ended'):
        raise ValueError('Expected a live failed parent receipt')
    # Reuse the established exact parent goal, receipt, source and frozen
    # grounding checks. The two native phases it constructs are never used.
    checked_metadata = deepcopy(metadata)
    checked_metadata.setdefault('candidate_manifest_sha256', digest({'direct_revision': revision}))
    if compile_parent is None:
        validated = build_child_stage(parent_plan, parent_stage, parent_receipt, actual_state, checked_metadata)
        if validated['decision'] != 'prepared':
            raise ValueError(validated['reason'])
        parent = validated['stage']['child_recovery']
        observation_id = validated['stage']['observation_id']
    else:
        parent = compile_parent
        if (checked_metadata['source_state_sha256'] != parent['source_state_sha256']
                or checked_metadata['source_step'] != actual_state['step']
                or checked_metadata['original_goal'] != parent['undispatched_absolute_goal']
                or checked_metadata['observation_source_step'] != actual_state['step']
                or not isinstance(checked_metadata['observation_id'], str)
                or not checked_metadata['observation_id']):
            raise ValueError('Direct compile child metadata differs from its exact compile boundary')
        observation_id = checked_metadata['observation_id']
    failed = parent['parent_failed_expanded_index']
    steps = parent_stage['plan']['steps']
    for old in range(failed, len(steps)):
        location = parent_stage['locations'][old]
        semantic = location['semantic_step_index']
        if (type(semantic) is not int or not 0 <= semantic < len(parent_plan['steps']) or
                steps[old] != parent_plan['steps'][semantic]):
            raise ValueError('Original suffix differs from its frozen parent semantic action')
    by_index, inserted_count = {}, 0
    for raw in edits:
        if (not isinstance(raw, dict) or
                set(raw) - {'original_expanded_index', 'offset_delta_m', 'orientation', 'via'}):
            raise ValueError('Unexpected direct edit field')
        index = raw.get('original_expanded_index')
        if type(index) is not int or not failed <= index < len(steps):
            raise ValueError('Only original incomplete expanded indices may be edited')
        if index in by_index:
            raise ValueError('Duplicate original expanded index')
        if steps[index]['primitive'] != 'move':
            raise ValueError('Only original incomplete move points may be edited')
        pose_edit = _edit_pose({k:raw[k] for k in ('offset_delta_m', 'orientation')})
        via = raw.get('via', [])
        if not isinstance(via, list):
            raise ValueError('via must be a list')
        pose_edit['via'] = [_edit_pose(v) for v in via]
        if index != failed and via:
            original = parent_stage['selections'][index]
            if original.get('anchor', {}).get('kind') == 'current_eef':
                raise ValueError('Future current_eef plus via needs one shared actual-entry anchor; rebinding would repeat its relative offset')
            old_orientation = original.get('orientation')
            if isinstance(old_orientation, dict) and 'rpy_delta_tool_rad' in old_orientation:
                raise ValueError('Future relative tool rotation plus via needs one shared actual-entry orientation; rebinding would repeat its rotation')
            if old_orientation == 'preserve':
                prior_explicit = False
                for proposed in [*pose_edit['via'], pose_edit]:
                    if proposed['orientation'] == 'preserve' and prior_explicit:
                        raise ValueError('Future preserve after a changed via orientation needs one shared actual-entry orientation; endpoint meaning would change')
                    prior_explicit |= proposed['orientation'] != 'preserve'
        inserted_count += len(via)
        if inserted_count > 3:
            raise ValueError('At most three inserted via points per direct child')
        by_index[index] = pose_edit
        if steps[index].get('linear_push') is not None:
            raise ValueError('Continuous-contact linear_push needs its original execution path')
    if failed not in by_index:
        raise ValueError('Direct child must edit and retain the actual failed point')
    if compile_parent is None:
        _check_first_attempt(parent, by_index[failed], actual_state)
    else:
        _check_compile_first_attempt(parent, by_index[failed], actual_state)

    remaining_semantics = []
    for old in range(failed, len(steps)):
        semantic = parent_stage['locations'][old]['semantic_step_index']
        if semantic not in remaining_semantics:
            remaining_semantics.append(semantic)
    semantic_map = {old:new for new, old in enumerate(remaining_semantics)}
    plan = deepcopy(parent_plan)
    plan['source_step'] = actual_state['step']
    plan['steps'] = [_execution_step(parent_plan['steps'][old]) for old in remaining_semantics]
    stage = dict(semantic_plan=deepcopy(plan), plan=deepcopy(plan),
                 source_step=actual_state['step'], observation_id=observation_id,
                 selections=[], conditions=[], frozen_packets=[], cloud_views=[], locations=[],
                 execution_receipts=[], needs_observation=False)
    stage['plan']['steps'] = []
    internal, expanded_mapping = [], []
    for old in range(failed, len(steps)):
        edit = by_index.get(old)
        proposals = ([*edit['via'], {k:edit[k] for k in ('offset_delta_m', 'orientation')}]
                     if edit is not None else [None])
        for point_index, proposal in enumerate(proposals):
            inserted = point_index < len(proposals) - 1
            direct = old == failed
            original_location = parent_stage['locations'][old]
            location = dict(semantic_step_index=semantic_map[original_location['semantic_step_index']],
                            waypoint_index=original_location['waypoint_index'],
                            grounding_source_step=actual_state['step'] if direct else original_location['grounding_source_step'],
                            original_expanded_step_index=old, original_location=deepcopy(original_location),
                            original_selection=deepcopy(parent_stage['selections'][old]),
                            parent_condition=deepcopy(parent_stage['conditions'][old]),
                            direct_revision_inserted=inserted)
            if proposal is not None:
                location['direct_revision_edit'] = deepcopy(proposal)
            if direct:
                location['native_recovery_phase'] = 'direct_pose'
                selection = _absolute(parent['original_goal'], proposal)
                internal.append(len(stage['locations']))
            else:
                selection = (deepcopy(parent_stage['selections'][old]) if proposal is None else
                             _symbolic(parent_stage['selections'][old], proposal))
            condition = deepcopy(parent_stage['conditions'][old])
            if direct:
                condition = {'kind':'always' if not stage['locations'] else 'previous_motion_converged'}
            elif inserted or (len(proposals) > 1):
                # Keep the original prerequisite on the first inserted point;
                # subsequent inserted/endpoint points require actual convergence.
                if point_index:
                    condition = {'kind':'previous_motion_converged'}
            stage['plan']['steps'].append(_execution_step(steps[old]))
            stage['selections'].append(selection)
            stage['conditions'].append(condition)
            stage['locations'].append(location)
            stage['frozen_packets'].append(_fresh_packet(parent_stage['frozen_packets'][old]))
            stage['cloud_views'].append(deepcopy(parent_stage['cloud_views'][old]))
            expanded_mapping.append(dict(child_expanded_index=len(stage['locations']) - 1,
                                         original_expanded_index=old, inserted=inserted))
    provenance = dict(
        schema='sketchik.child-direct-pose-recovery.v1',
        parent_semantic_plan=deepcopy(parent_plan), parent_expanded_plan=deepcopy(parent_stage['plan']),
        parent_original_expressions=[dict(expanded_index=i, step=deepcopy(step),
            selection=deepcopy(parent_stage['selections'][i]),
            condition=deepcopy(parent_stage['conditions'][i]),
            location=deepcopy(parent_stage['locations'][i])) for i, step in enumerate(steps)],
        parent_frozen_stage_sha256=digest(public(parent_stage)),
        parent_failure_receipt=public(parent_receipt), parent_receipt_sha256=digest(public(parent_receipt)),
        parent_failed_expanded_index=failed, parent_failed_location=parent['parent_failed_location'],
        completed_parent_prefix_indices=list(range(failed)),
        original_remaining_expanded_indices=list(range(failed, len(steps))),
        original_goal=parent['original_goal'], original_goal_converged=False,
        actual_source_state=parent['actual_source_state'], source_state_sha256=parent['source_state_sha256'],
        goal_representation_equivalence=parent['goal_representation_equivalence'],
        revision=deepcopy(revision), revision_sha256=digest(revision),
        candidate_manifest_sha256=checked_metadata['candidate_manifest_sha256'],
        internal_indices=internal, original_suffix_start=len(internal),
        expanded_mapping=expanded_mapping, inserted_via_count=inserted_count,
        failed_delta_frame='world', suffix_delta_frame='original offset_frame',
        original_hard_constraints=deepcopy(parent_plan.get('hard_constraints', [])),
        semantic_constraints_program_certified=False, semantic_constraints_status='unverified model proposal',
        authority='User-authorized T2 model direct redraw after T1 failure; original automatic micro-repair limits are provenance only',
        program_micro_repair_disabled=True, original_failed_result_unchanged=True,
        collision_certified=False, contact_certified=False, task_success_certified=False,
        conditions_scope='Original prerequisites retained; first failed prerequisite proved by parent; inserted ordering requires actual convergence.')
    stage['child_recovery'] = provenance
    if compile_parent is not None:
        provenance.update(entry_kind='ik_compile_zero_dispatch',
            schema='sketchik.child-direct-compile-recovery.v1',
            compile_boundary_proof=deepcopy(compile_parent),
            undispatched_absolute_goal=deepcopy(parent['undispatched_absolute_goal']),
            original_target_dispatched=False, original_goal_converged=None,
            original_compile_rejection_unchanged=True,
            authority='Explicit experimental direct redraw after zero-dispatch IK compilation rejection; T1 status is recorded separately')
        provenance.pop('original_failed_result_unchanged')
    provenance['frozen_child_contract_sha256'] = digest(child_contract(stage))
    return dict(decision='prepared', plan=plan, stage=stage,
                plan_sha256=digest(plan), stage_sha256=digest(stage))


def build_direct_child(parent_plan, parent_stage, parent_receipt, actual_state, metadata, revision):
    """Return one independent complete proposed batch, or a zero-action defer."""
    try:
        return _build(parent_plan, parent_stage, parent_receipt, actual_state, metadata, revision)
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError) as error:
        return dict(decision='defer', reason=str(error), actions=0,
                    revision=deepcopy(revision),
                    original_hard_constraints=deepcopy(parent_plan.get('hard_constraints', [])))


def build_direct_compile_child(parent_plan, parent_stage, parent_receipt, actual_state,
                               metadata, revision, execution_observation):
    """Independent child for an undispached IK target; never fabricates a result."""
    from compile_failure import validate_compile_boundary
    try:
        parent = validate_compile_boundary(parent_plan, parent_stage, parent_receipt,
                                          actual_state, execution_observation)
        return _build(parent_plan, parent_stage, parent_receipt, actual_state,
                      metadata, revision, compile_parent=parent)
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError) as error:
        return dict(decision='defer', reason=str(error), actions=0,
                    revision=deepcopy(revision),
                    original_hard_constraints=deepcopy(parent_plan.get('hard_constraints', [])))
