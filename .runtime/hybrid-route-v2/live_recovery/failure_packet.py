"""Current failure and the complete original intent, without evaluator state."""
from copy import deepcopy
import json
import numpy as np
from scipy.spatial.transform import Rotation
from sketchik.motion_record import source_state, record_digest


def current_reference_context(latest, state):
    """Reuse a small current public geometry card; never solve or infer a pose."""
    unavailable = dict(status='current_public_geometry_unavailable', source_step=state['step'])
    if not latest or latest.get('source_step') != state['step']:
        return unavailable
    try:
        if source_state(latest['robot_state']) != source_state(state):
            return unavailable
    except (KeyError, ValueError, TypeError):
        return unavailable
    geometry = latest.get('geometry') or {}
    mechanical = geometry.get('robot_gripper_geometry') or {}
    mechanical_keys = ('source_step', 'unit', 'axis_meaning', 'current_inner_jaw_gap_m',
        'pad_centres_in_eef_tool_m', 'pad_midpoint_in_eef_tool_m', 'hand_bounds_in_eef_tool_m',
        'hand_span_xyz_m', 'meaning')
    hand = ({k:deepcopy(mechanical[k]) for k in mechanical_keys if k in mechanical}
            if mechanical.get('source_step') == state['step'] else {'status':'unavailable'})
    references = latest.get('reference_geometry') or {}
    if references.get('source_step') != state['step']:
        references = {'status':'unavailable'}
    else:
        references = {k:deepcopy(references[k]) for k in ('source_step',
            'references_at_current_orientation', 'held_reference_available', 'held_object_id',
            'held_observed_principal_projections', 'held_projection_scope', 'meaning') if k in references}
    dims = {}
    dimension_keys = ('object_dimensions_m', 'dimensions_frame', 'dimensions_kind',
        'dimension_source_step', 'dimensions_valid', 'dimension_invalidated_at_step',
        'dimension_invalidation_reason', 'complete_dimensions_known', 'source_steps', 'scope',
        'status', 'opening_measurement_status', 'opening_cross_sections',
        'current_operation_surface_ranges', 'current_observed_shape', 'current_shape_status')
    for owner, card in (latest.get('dimensions') or {}).get('objects', {}).items():
        dims[owner] = {k:deepcopy(card[k]) for k in dimension_keys if k in card}
    held = geometry.get('carried_observed_geometry') or {}
    held_status = {k:deepcopy(held[k]) for k in ('object_id', 'reference_available',
        'validity', 'suspension_kind', 'source_step', 'reference_step', 'method',
        'geometry_status', 'reason', 'rigid_attachment_verified') if k in held}
    visible = held.get('visible_support') or {}
    held_status['visible_support'] = {k:deepcopy(visible[k]) for k in
        ('status', 'meaning', 'scope') if k in visible}
    return dict(status='existing_same_stop_public_geometry', source_step=state['step'],
        mechanical_hand=hand, reference_geometry=references, observed_object_dimensions=dims,
        held_reference_status=held_status,
        contact_warning=deepcopy(latest.get('contact_warning')),
        held_claim_by_A=deepcopy(latest.get('held_claim')),
        scope='Measured public evidence only; no contact, attachment, free-space or task-success certificate. '
              'Direct failed-point edits rotate about EEF. Current pad/held reference offsets are not '
              'target-orientation offsets. Changing orientation at fixed EEF XYZ may move the intended '
              'contact or held bottom. Original future symbolic references still use the normal compiler.')


def observed_motion_witness(result):
    """Retain existing sampled entrance-cloud evidence without diagnosing contact."""
    witness = result.get('observed_trajectory_overlap') or {}
    if (not witness or not result.get('compiled_motion_id')
            or witness.get('compiled_motion_id') != result['compiled_motion_id']
            or witness.get('entry_step') != result.get('tracking', {}).get('source_step_start')):
        return {'status':'no_matching_recorded_motion_witness'}
    parts = [{k:deepcopy(part[k]) for k in ('part', 'part_role', 'first_sample_index',
        'observed_point_world_m', 'observed_voxels', 'endpoint_observed_point_world_m') if k in part}
        for part in witness.get('parts_with_overlap', [])]
    return dict(status='recorded_entrance_cloud_at_sampled_command_poses',
        **{k:deepcopy(witness[k]) for k in ('entry_step', 'observation_id', 'compiled_motion_id', 'scope') if k in witness},
        parts_with_overlap=parts, physical_contact_cause_certified=False,
        meaning='Observed voxels at the motion entrance compared with sampled robot command poses. '
                'Not current stop contacts, continuous collision coverage or verified environment-object identity; '
                'a nearby voxel may belong to the held object. Do not assume every overlap is an obstacle.')


INSTRUCTIONS = """Choose a recovery route for this original robot sketch.
Numerical IK found a target, but actual execution did not converge to it. This is not an assertion that IK has no solution or that a particular object caused a collision.
The complete original sketch and its actual progress are below. Already completed actions must not replay. OPEN/CLOSE listed as pending have not happened.
For a reconfiguration candidate, the program retains the current FULL hand position and orientation while adjusting the arm, followed by the SAME original absolute hand goal. The later approach must be recompiled from the real measured preconfiguration. If explicitly offered, C0 instead proposes accepting the measured terminal pose and executing only the original pending actions; it does NOT claim the old numeric goal was reached. Zero motion is not automatically better. Select C0 only if the actual evidence supports the intended contact, object and remaining actions. Predicted pictures and point overlaps are incomplete observations, not collision or grasp certificates.
Compare the proposals with the original object, destination, grip/contact meaning and pending actions. Select an existing candidate ID or defer if none preserves that meaning. Do not calculate a new pose, infer task success, or request tools.
When BEFORE and STOP images are provided, compare what actually changed. Robot travel alone does not mean the target object moved. Existing measured surface relations are observations with uncertain part identity, not automatic success tests. The current failed step's intended effect remains unfinished unless the visible evidence supports that effect already being sufficient. C0 followed by withdrawal alone cannot finish an effect that is still visibly missing. A numerical route may change the arm configuration without changing the hand contact pose; do not assume it fixes every hand-contact problem.
Positions are world metres, quaternion order xyzw. WORLD +Z is up. Tool local +X is the finger closing axis; local +Z points along the fingers. Current images are real images at the stopped step.
Return JSON only: {"decision":"select","candidate_id":"EXISTING_ID","reason":"brief reason"} or {"decision":"defer","reason":"brief reason"}.
"""


def failure_context(plan, stage, receipt, actual_state, handoff):
    """Do not turn a successful receipt, stale result or pending event into failure."""
    if receipt.get('commands_completed') or receipt.get('episode_ended'):
        raise ValueError('Only a live actual motion failure can enter this experiment')
    index = receipt.get('failed_step_index')
    steps = stage['plan']['steps']
    if type(index) is not int or not 0 <= index < len(steps):
        raise ValueError('Missing actual failed expanded index')
    if stage['semantic_plan'] != plan or steps[index]['primitive'] != 'move':
        raise ValueError('Original semantic plan and actual move required')
    if 'linear_push' in steps[index]:
        raise ValueError('Continuous contact manipulation requires the original A recovery')
    actual = source_state(actual_state)
    if receipt.get('source_step') != actual['step']:
        raise ValueError('Failure receipt is not the current boundary')
    recorded = {s['expanded_step_index']: s for s in receipt.get('steps', [])}
    row = recorded.get(index, {})
    result = row.get('result', {})
    failure = row.get('recovery_failure') or {}
    if (failure.get('failure_stage','motion') != 'motion'
            or failure.get('executed', True) is not True
            or type(result.get('actions')) is not int or result['actions'] <= 0):
        raise ValueError('An actually executed motion failure is required')
    if row.get('completed') or result.get('converged') is not False:
        raise ValueError('No actual nonconverged motion result at this point')
    if source_state(result.get('state', {})) != actual:
        raise ValueError('Current failure result disagrees with actual robot state')
    for i in range(index):
        if recorded.get(i, {}).get('completed') is not True:
            raise ValueError('Completed prefix is not established')
    if any(i > index for i in recorded):
        raise ValueError('An event after the failed point already took effect')
    # A continuation goal may be the last actually dispatched absolute goal.
    params = result.get('continuation_goal') or row.get('parameters', {})
    goal = {k: deepcopy(params[k]) for k in ('position', 'quaternion_xyzw')}
    p = np.asarray(goal['position'], float); q = np.asarray(goal['quaternion_xyzw'], float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p,q]).all():
        raise ValueError('Full finite actual absolute goal required')
    if not np.isclose(np.linalg.norm(q), 1., atol=1e-6):
        raise ValueError('Normalized goal orientation required')
    full = []
    for i, step in enumerate(steps):
        full.append(dict(original_expanded_index=i, action=deepcopy(step),
            original_location=deepcopy(stage['locations'][i]),
            selection=deepcopy(stage['selections'][i]), condition=deepcopy(stage['conditions'][i]),
            status='COMPLETED_BEFORE_STOP' if i < index else
                'CURRENT_STOPPED_TARGET_NOT_REACHED' if i == index else 'NOT_DISPATCHED'))
    rotation = Rotation.from_quat(actual['quaternion_xyzw'])
    delta = np.asarray(actual['position']) - p
    return dict(task=deepcopy(handoff.get('task')), original_subtask=plan.get('subtask'),
        unfinished_parent_step=dict(original_expanded_index=index,
            intent=deepcopy(steps[index].get('intent')),
            target_id=deepcopy(steps[index].get('target_id')),
            original_goal_reached=False, intended_effect_status='not_established'),
        original_constraints={k: deepcopy(plan.get(k, [])) for k in
            ('hard_constraints', 'preferences', 'expected_effects', 'object_goals')},
        original_object_definitions=[{k:deepcopy(o[k]) for k in
            ('object_id','description','shape_motion','component_ids','interactions','required_surfaces') if k in o}
            for o in handoff.get('objects', [])], complete_original_steps=full,
        actual_stop=dict(reason='actual_motion_target_not_reached', source_step=actual['step'],
            original_expanded_index=index, reported_converged=False,
            measured_actual_minus_target_world_m=delta.tolist(),
            measured_position_error_m=float(np.linalg.norm(delta)),
            measured_rotation_error_deg=float(np.rad2deg(
                (rotation * Rotation.from_quat(q).inv()).magnitude())),
            recent_progress=result.get('motion_progress',{}).get('recent_progress','unknown'),
            actions=result.get('actions','unknown'), physical_cause='not_determined'),
        actual_robot_state=actual, last_dispatched_absolute_goal=goal,
        observed_motion_witness=observed_motion_witness(result),
        tool_axes_world=dict(closing=rotation.as_matrix()[:,0].tolist(),
            finger_forward=rotation.as_matrix()[:,2].tolist()),
        last_dispatched_goal_axes_world=dict(
            closing=Rotation.from_quat(q).as_matrix()[:,0].tolist(),
            finger_forward=Rotation.from_quat(q).as_matrix()[:,2].tolist()),
        parent_receipt_sha256=record_digest(receipt), source_state_sha256=record_digest(actual))


def request(context, shown_rows, images):
    if not 1 <= len(shown_rows) <= 3:
        raise ValueError('One to three explicit proposals required')
    ids = [r['candidate_id'] for r in shown_rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Unique candidate IDs required')
    return dict(prompt=INSTRUCTIONS+'\n'+json.dumps(dict(context=context,
        program_proposals=shown_rows), ensure_ascii=False, separators=(',',':'), allow_nan=False),
        images=deepcopy(images), max_new_tokens=160, max_input_tokens=11000, seed=139)
