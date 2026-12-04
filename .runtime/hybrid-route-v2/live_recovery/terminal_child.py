"""Seal a candidate to continue the original intent from the measured stop.

Construction is offline. It dispatches nothing, does not create a motion receipt
and does not accept the candidate on behalf of B. The standard executor owns
all future point binding, conditions, gripper events and observed state updates.
"""
from copy import deepcopy
import math

from child_stage import build_child_stage, child_contract, digest, full_pose, public

MOTION = {'move', 'rotate_roll', 'rotate_pitch', 'rotate_yaw'}


def _goal_difference(actual, nominal):
    a = full_pose(actual)
    b = full_pose(nominal)
    translation = math.dist(a['position'], b['position'])
    qa, qb = a['quaternion_xyzw'], b['quaternion_xyzw']
    # The shorter of the two equivalent quaternion chords handles q and -q.
    qa = [x / math.hypot(*qa) for x in qa]
    qb = [x / math.hypot(*qb) for x in qb]
    chord = min(math.dist(qa, qb), math.dist(qa, [-x for x in qb]))
    return translation, math.degrees(4 * math.asin(min(1., chord / 2)))


def _check_conditions(actions, conditions, parent_start):
    seen_child_motion = False
    for offset, (action, condition) in enumerate(zip(actions, conditions)):
        opening = action['primitive'] == 'release' or (
            action['primitive'] == 'set_gripper' and action.get('command') == 'open')
        # compile_step's implicit OPEN prerequisite depends on the ORIGINAL
        # index. Slicing into a new batch must never turn that into 'always'.
        default = 'previous_motion_converged' if opening and parent_start + offset > 0 else 'always'
        if condition is None:
            condition = {}
        if not isinstance(condition, dict) or set(condition) - {'kind'}:
            raise ValueError('Unresolved original condition needs the same A')
        kind = condition.get('kind', default)
        if kind not in ('always', 'previous_motion_converged'):
            raise ValueError('Original condition needs additional evidence')
        if kind == 'previous_motion_converged' and not seen_child_motion:
            raise ValueError('Original condition requires actual preceding motion convergence')
        seen_child_motion |= action['primitive'] in MOTION


def build_terminal_child_stage(parent_plan, frozen_binding, failure_receipt, actual_state, selected_metadata):
    """Return a sealed complete C0 continuation candidate or a zero-action defer.

    A parent-specific hard constraint without a machine interpretation remains
    for the same A to resolve. Existing per-point pose bounds, when explicitly
    supplied for this point, are checked against the measured full pose.
    No default displacement, angular allowance or support threshold is assumed.
    """
    def defer(reason):
        return dict(decision='defer', reason=reason, actions=0,
                    original_hard_constraints=deepcopy(parent_plan.get('hard_constraints', [])))

    if failure_receipt.get('commands_completed') or failure_receipt.get('episode_ended'):
        return defer('Expected a live failed parent receipt')
    validated = build_child_stage(parent_plan, frozen_binding, failure_receipt, actual_state, selected_metadata)
    if validated['decision'] != 'prepared':
        return defer(validated['reason'])

    try:
        stage = validated['stage']
        provenance = stage['child_recovery']
        index = provenance['parent_failed_expanded_index']
        parent_steps = frozen_binding['plan']['steps']
        remaining = parent_steps[index + 1:]
        if not remaining:
            return defer('No remaining original action; terminal acceptance cannot finish a task')
        # Standard successful moves replace a single last_contact_binding only
        # when the bound cloud/image anchor refers to the move's own target.
        # At the parent failure we have no fresh binding for the contact.
        fresh_target = None
        for action, selection in zip(remaining, frozen_binding['selections'][index + 1:]):
            target = action.get('target_id')
            if (action['primitive'] == 'move' and target is not None
                    and action.get('reference_target_id', target) == target
                    and selection.get('anchor', {}).get('kind') in ('cloud_point', 'image_point')):
                fresh_target = target
            elif action['primitive'] in ('set_gripper', 'release'):
                if action.get('command') == 'close' and target is not None and fresh_target != target:
                    return defer('Targeted CLOSE lacks a verified contact binding from a preceding same-target cloud/image move')
                fresh_target = None
        _check_conditions(remaining, frozen_binding['conditions'][index + 1:], index + 1)
        if parent_plan.get('hard_constraints'):
            return defer('Original hard constraints need an explicit interpretation at the measured stop')
        failed = parent_steps[index]
        position_error, angle_error = _goal_difference(actual_state, provenance['original_goal'])
        if failed.get('grasp_pose_slack') is not None:
            return defer('Original grasp patch and pad bounds require separate evidence')
        for bound in failed.get('endpoint_slack', []):
            if bound['waypoint_index'] == provenance['parent_failed_location']['waypoint_index']:
                position_limit = bound['max_position_m']
                angle_limit = bound.get('max_rotation_deg', 0.)
                if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                       for v in (position_limit, angle_limit)):
                    return defer('Invalid original explicit waypoint bounds')
                if position_error > position_limit or angle_error > angle_limit:
                    return defer('Actual stop exceeds the original explicit waypoint bounds')

        # build_child_stage has already validated the full parent/source and
        # grouped all remaining authored points. Remove both hypothetical
        # native phases from every parallel stage array before sealing C0.
        plan = deepcopy(validated['plan'])
        plan['steps'] = plan['steps'][2:]
        stage['semantic_plan'] = deepcopy(plan)
        stage['plan']['steps'] = stage['plan']['steps'][2:]
        for field in ('locations', 'selections', 'conditions', 'cloud_views', 'frozen_packets'):
            stage[field] = stage[field][2:]
        for location in stage['locations']:
            location['semantic_step_index'] -= 2
        stage['child_recovery'] = dict(
            schema='sketchik.child-measured-terminal.v1',
            interpretation='8B proposes measured terminal acceptance; original absolute goal NOT numerically reached',
            requires_explicit_selection=True, original_goal_converged=False,
            acceptance_physical_steps=0, internal_indices=[], original_suffix_start=0,
            parent_semantic_plan=provenance['parent_semantic_plan'],
            parent_expanded_plan=provenance['parent_expanded_plan'],
            parent_failure_receipt=provenance['parent_failure_receipt'],
            parent_receipt_sha256=digest(failure_receipt),
            parent_failed_expanded_index=index, parent_failed_location=provenance['parent_failed_location'],
            completed_parent_prefix_indices=list(range(index)),
            original_remaining_expanded_indices=list(range(index + 1, len(parent_steps))),
            original_goal=provenance['original_goal'], measured_terminal_pose=full_pose(actual_state),
            measured_position_error_m=position_error, measured_rotation_error_deg=angle_error,
            actual_source_state=public(actual_state), source_state_sha256=provenance['source_state_sha256'],
            candidate_manifest_sha256=provenance['candidate_manifest_sha256'])
        stage['child_recovery']['frozen_child_contract_sha256'] = digest(child_contract(stage))
        return dict(decision='prepared', plan=plan, stage=stage, plan_sha256=digest(plan), stage_sha256=digest(stage))
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as error:
        return defer(str(error))
