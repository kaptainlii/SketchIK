from copy import deepcopy
import math

import pytest

from child_stage import child_contract, digest
from direct_child import build_direct_child
from test_child_stage import example


def revision(index=1, delta=None, orientation='preserve', via=None):
    edit = dict(original_expanded_index=index, offset_delta_m=delta or [0., 0., 0.],
                orientation=orientation)
    if via is not None:
        edit['via'] = via
    return dict(decision='revise', reason='Retain the observed support and original task intent while revising the approach.',
                edits=[edit])


def test_complete_independent_child_does_not_replay_prefix_and_preserves_parent():
    args = example()
    before = deepcopy(args)
    rev = revision(delta=[.04, -.01, .02])
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared' and args == before
    stage = out['stage']
    assert [x['primitive'] for x in stage['plan']['steps']] == ['move', 'set_gripper', 'move']
    assert [x['original_expanded_step_index'] for x in stage['locations']] == [1, 2, 3]
    assert stage['execution_receipts'] == []
    assert stage['source_step'] == args[3]['step']
    assert stage['selections'][0]['position'] == pytest.approx([.14, .19, .31])
    assert stage['selections'][0]['quaternion_xyzw'] == args[4]['original_goal']['quaternion_xyzw']
    assert stage['selections'][1:] == args[1]['selections'][2:]
    assert stage['conditions'][1:] == args[1]['conditions'][2:]
    assert stage['child_recovery']['parent_failure_receipt'] == args[2]
    assert stage['child_recovery']['parent_semantic_plan'] == args[0]
    assert stage['child_recovery']['parent_expanded_plan'] == args[1]['plan']
    assert stage['child_recovery']['parent_original_expressions'][0]['selection'] == args[1]['selections'][0]
    assert stage['child_recovery']['completed_parent_prefix_indices'] == [0]
    assert stage['child_recovery']['frozen_child_contract_sha256'] == digest(child_contract(stage))
    assert out['stage_sha256'] == digest(stage) and out['plan_sha256'] == digest(out['plan'])


def test_failed_relative_point_uses_dispatched_absolute_goal_once_even_if_state_changes():
    args = list(example())
    args[1]['selections'][1] = dict(anchor={'kind':'current_eef'}, reference='eef',
        offset_frame='tool', offset_m=[0., 0., .5], orientation='preserve')
    rev = revision(delta=[0., .03, 0.], via=[dict(offset_delta_m=[.01, 0., .04], orientation='preserve')])
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared'
    stage = out['stage']
    assert stage['selections'][0]['position'] == pytest.approx([.11, .2, .33])
    assert stage['selections'][1]['position'] == pytest.approx([.1, .23, .29])
    assert all('anchor' not in p for p in stage['selections'][:2])
    assert [x['native_recovery_phase'] for x in stage['locations'][:2]] == ['direct_pose', 'direct_pose']
    assert stage['child_recovery']['internal_indices'] == [0, 1]
    assert stage['child_recovery']['failed_delta_frame'] == 'world'
    assert stage['conditions'][:2] == [{'kind':'always'}, {'kind':'previous_motion_converged'}]
    assert stage['locations'][1]['original_selection']['offset_m'] == [0., 0., .5]


@pytest.mark.parametrize('frame', ['world', 'tool', 'opening'])
def test_future_point_preserves_anchor_reference_frame_and_never_prebinds_relative(frame):
    args = list(example())
    original = args[1]['selections'][3]
    original['offset_frame'] = frame
    original['orientation'] = {'rpy_delta_tool_rad':[0., 0., .2]}
    rev = revision()
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[.05, -.02, .01], orientation='preserve'))
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared'
    suffix = out['stage']['selections'][-1]
    assert suffix['anchor'] == original['anchor'] and suffix['reference'] == original['reference']
    assert suffix['offset_frame'] == frame and suffix['offset_m'] == pytest.approx([.05, -.02, .14])
    assert suffix['orientation'] == original['orientation']
    assert 'position' not in suffix and 'quaternion_xyzw' not in suffix
    assert out['stage']['locations'][-1]['grounding_source_step'] == 0
    assert '_resolved_relative_eef' not in out['stage']
    assert 'runtime_cache' not in out['stage']['frozen_packets'][-1]


def test_full_orientation_and_future_world_directions_are_not_partial_pose_changes():
    args = example()
    direction = dict(finger_direction=[0., 1., 0.], closing_axis=[1., 0., 0.])
    rev = revision(orientation=direction)
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[0., 0., 0.], orientation=direction))
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared'
    quaternion = out['stage']['selections'][0]['quaternion_xyzw']
    assert len(quaternion) == 4 and sum(v*v for v in quaternion) == pytest.approx(1.)
    assert abs(quaternion[0]) == pytest.approx(math.sqrt(.5))
    assert out['stage']['selections'][-1]['orientation'] == direction
    assert out['stage']['selections'][-1]['offset_frame'] == args[1]['selections'][-1]['offset_frame']


def test_gripper_wait_rotate_events_are_exact_and_cannot_be_edited():
    args = list(example())
    stage = args[1]
    for primitive, selection in [('wait', {'steps':3}), ('rotate_yaw', {'angle_rad':.2})]:
        step = dict(primitive=primitive, target_id='item', intent='Original pending event')
        semantic = len(args[0]['steps'])
        args[0]['steps'].append(deepcopy(step))
        stage['semantic_plan']['steps'].append(deepcopy(step))
        stage['plan']['steps'].append(step)
        stage['locations'].append(dict(semantic_step_index=semantic, waypoint_index=0, grounding_source_step=0))
        stage['selections'].append(selection)
        stage['conditions'].append({'kind':'always'})
        stage['frozen_packets'].append(deepcopy(stage['frozen_packets'][-1]))
        stage['cloud_views'].append(deepcopy(stage['cloud_views'][-1]))
    out = build_direct_child(*args, revision())
    assert out['decision'] == 'prepared'
    for old in (2, 4, 5):
        new = old - 1
        assert out['stage']['plan']['steps'][new] == stage['plan']['steps'][old]
        assert out['stage']['selections'][new] == stage['selections'][old]
        bad = revision()
        bad['edits'].append(dict(original_expanded_index=old, offset_delta_m=[0., 0., 0.], orientation='preserve'))
        assert build_direct_child(*args, bad)['decision'] == 'defer'


@pytest.mark.parametrize('index', [-1, 0, 2, 4, True, 1.0])
def test_only_incomplete_original_move_indices_are_editable(index):
    out = build_direct_child(*example(), revision(index=index))
    assert out['decision'] == 'defer' and out['actions'] == 0 and 'stage' not in out


def test_failed_point_cannot_be_skipped_and_duplicate_edits_are_not_deduplicated():
    assert build_direct_child(*example(), revision(index=3))['decision'] == 'defer'
    rev = revision()
    rev['edits'].append(deepcopy(rev['edits'][0]))
    assert build_direct_child(*example(), rev)['decision'] == 'defer'


def stagnant_example():
    args = list(example())
    row = args[2]['steps'][-1]
    row['result']['motion_progress'] = {'recent_progress': False}
    row['recovery_failure']['actual_motion'] = deepcopy(row['result'])
    return args


def test_same_stagnant_goal_or_only_future_edits_defer_without_changing_parent():
    args = stagnant_example()
    before = deepcopy(args)
    rev = revision()
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[.02, 0., 0.], orientation='preserve'))
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'defer' and out['actions'] == 0
    assert 'same stagnant absolute goal' in out['reason']
    assert args == before


def test_noop_entrance_vias_cannot_disguise_stagnant_goal_retry():
    args = stagnant_example()
    rev = revision(via=[dict(offset_delta_m=[0., 0., .01], orientation='preserve')] * 3)
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'defer' and out['actions'] == 0
    assert 'same stagnant absolute goal' in out['reason']


def test_genuinely_changed_approach_may_return_to_original_goal():
    args = stagnant_example()
    rev = revision(via=[dict(offset_delta_m=[.02, 0., .02], orientation='preserve')])
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared'
    assert out['stage']['selections'][0]['position'] == pytest.approx([.12, .2, .31])
    assert out['stage']['selections'][1] == args[4]['original_goal']
    assert out['stage']['child_recovery']['revision'] == rev


def test_small_real_correction_is_not_rejected_using_five_mm_arrival_tolerance():
    out = build_direct_child(*stagnant_example(), revision(delta=[.001, 0., 0.]))
    assert out['decision'] == 'prepared'
    assert out['stage']['selections'][0]['position'] == pytest.approx([.101, .2, .29])


def test_accepting_actual_as_revised_endpoint_is_not_same_stagnant_goal_retry():
    args = stagnant_example()
    out = build_direct_child(*args, revision(delta=[0., 0., .01]))
    assert out['decision'] == 'prepared'
    assert out['stage']['selections'][0]['position'] == pytest.approx(args[3]['position'])


def test_user_authorized_model_redraw_keeps_old_program_limits_only_as_provenance():
    args = list(example())
    old = dict(allow_local_detour=False,
               endpoint_slack=[{'waypoint_index':1, 'max_position_m':.001, 'max_rotation_deg':0.}],
               grasp_pose_slack={'max_position_m':.001})
    for step in (args[0]['steps'][0], args[1]['semantic_plan']['steps'][0], *args[1]['plan']['steps'][:2]):
        step.update(deepcopy(old))
    direction = dict(finger_direction=[1., 0., 0.], closing_axis=[0., 1., 0.])
    out = build_direct_child(*args, revision(delta=[.2, 0., 0.], orientation=direction))
    assert out['decision'] == 'prepared'
    child = out['stage']
    assert child['selections'][0]['position'][0] == pytest.approx(.3)
    assert child['plan']['steps'][0]['allow_local_detour'] is False
    assert 'endpoint_slack' not in child['plan']['steps'][0]
    assert 'grasp_pose_slack' not in child['plan']['steps'][0]
    assert child['child_recovery']['parent_semantic_plan']['steps'][0]['endpoint_slack'] == old['endpoint_slack']
    assert child['child_recovery']['program_micro_repair_disabled'] is True
    assert 'User-authorized T2' in child['child_recovery']['authority']


def test_original_constraints_remain_unverified_not_falsely_certified():
    args = list(example())
    constraints = ['Keep original support and avoid contact', {'max_travel_m':.01, 'must_keep_upright':True}]
    args[0]['hard_constraints'] = deepcopy(constraints)
    args[1]['semantic_plan']['hard_constraints'] = deepcopy(constraints)
    args[1]['plan']['hard_constraints'] = deepcopy(constraints)
    out = build_direct_child(*args, revision(delta=[.15, 0., 0.]))
    assert out['decision'] == 'prepared'
    assert out['plan']['hard_constraints'] == constraints
    provenance = out['stage']['child_recovery']
    assert provenance['original_hard_constraints'] == constraints
    assert provenance['semantic_constraints_program_certified'] is False
    assert provenance['semantic_constraints_status'] == 'unverified model proposal'
    assert provenance['collision_certified'] is False and provenance['contact_certified'] is False
    assert provenance['task_success_certified'] is False
    assert provenance['revision']['reason'] == revision()['reason']


@pytest.mark.parametrize('delta', [[float('nan'), 0., 0.], [float('inf'), 0., 0.], [True, 0., 0.],
                                 [0., 0.], 'bad', [None, 0., 0.]])
def test_finite_numeric_delta_validation(delta):
    rev = revision()
    rev['edits'][0]['offset_delta_m'] = delta
    assert build_direct_child(*example(), rev)['decision'] == 'defer'


@pytest.mark.parametrize('orientation', [
    {'finger_direction':[0., 0., 0.], 'closing_axis':[1., 0., 0.]},
    {'finger_direction':[0., 0., 1.], 'closing_axis':[0., 0., 1.]},
    {'finger_direction':[0., 0., 1.], 'closing_axis':[1., 0., .1]},
    {'finger_direction':[0., 0., 1.]},
    {'finger_direction':[0., 0., float('nan')], 'closing_axis':[1., 0., 0.]},
    {'quaternion_xyzw':[0., 0., 0., 1.]}, None, [0., 0., 0., 1.]])
def test_orientation_requires_complete_finite_orthogonal_world_directions(orientation):
    assert build_direct_child(*example(), revision(orientation=orientation))['decision'] == 'defer'


def test_insertions_share_global_limit_and_do_not_count_against_original_waypoint_limit():
    via = [dict(offset_delta_m=[0., .01 * i, .02], orientation='preserve') for i in range(3)]
    out = build_direct_child(*example(), revision(via=via))
    assert out['decision'] == 'prepared' and len(out['stage']['plan']['steps']) == 6
    assert out['stage']['child_recovery']['inserted_via_count'] == 3
    assert [m['inserted'] for m in out['stage']['child_recovery']['expanded_mapping']] == [True, True, True, False, False, False]
    assert build_direct_child(*example(), revision(via=via + [via[0]]))['decision'] == 'defer'
    rev = revision(via=via[:2])
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[0., 0., 0.], orientation='preserve', via=via[:2]))
    assert build_direct_child(*example(), rev)['decision'] == 'defer'


def test_future_insertions_are_symbolic_same_original_frame_and_goal_not_accumulated():
    args = list(example())
    args[1]['selections'][-1]['offset_frame'] = 'tool'
    args[1]['selections'][-1]['anchor'] = deepcopy(args[1]['selections'][0]['anchor'])
    rev = revision()
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[0., 0., .04], orientation='preserve',
        via=[dict(offset_delta_m=[0., .02, .03], orientation='preserve')]))
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared'
    selections = out['stage']['selections'][-2:]
    assert [x['offset_frame'] for x in selections] == ['tool', 'tool']
    assert selections[0]['offset_m'] == pytest.approx([0., .02, .16])
    assert selections[1]['offset_m'] == pytest.approx([0., 0., .17])
    assert out['stage']['child_recovery']['internal_indices'] == [0]
    assert all('position' not in x for x in selections)


@pytest.mark.parametrize('entry_dependency', ['current_eef', 'rpy_delta_tool_rad'])
def test_future_via_cannot_repeat_an_original_relative_offset_or_rotation(entry_dependency):
    args = list(example())
    if entry_dependency == 'rpy_delta_tool_rad':
        args[1]['selections'][-1]['anchor'] = deepcopy(args[1]['selections'][0]['anchor'])
        args[1]['selections'][-1]['orientation'] = {'rpy_delta_tool_rad':[0., 0., .2]}
    rev = revision()
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[0., 0., 0.], orientation='preserve',
        via=[dict(offset_delta_m=[0., 0., .03], orientation='preserve')]))
    before = deepcopy(rev)
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'defer' and out['actions'] == 0 and 'stage' not in out
    assert 'shared actual-entry' in out['reason']
    assert out['revision'] == before and rev == before


def test_future_preserve_cannot_inherit_a_changed_via_orientation_silently():
    args = list(example())
    args[1]['selections'][-1]['anchor'] = deepcopy(args[1]['selections'][0]['anchor'])
    direction = {'finger_direction':[1., 0., 0.], 'closing_axis':[0., 1., 0.]}
    rev = revision()
    rev['edits'].append(dict(original_expanded_index=3, offset_delta_m=[0., 0., 0.], orientation='preserve',
        via=[dict(offset_delta_m=[0., 0., .03], orientation=direction)]))
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'defer' and 'endpoint meaning would change' in out['reason']
    assert out['revision'] == rev
    # Explicit complete world orientations on every changed point remove
    # dependence on whichever orientation a preceding inserted point reached.
    rev['edits'][-1]['orientation'] = deepcopy(direction)
    out = build_direct_child(*args, rev)
    assert out['decision'] == 'prepared'
    assert all(p['orientation'] == direction for p in out['stage']['selections'][-2:])


def test_six_original_points_plus_three_insertions_keep_semantic_group_without_agent_limit():
    args = list(example())
    stage = args[1]
    # Five future exit points plus the failed point: six authored move points.
    for point in range(1, 5):
        for field in ('locations', 'selections', 'conditions', 'frozen_packets', 'cloud_views'):
            stage[field].append(deepcopy(stage[field][-1]))
        stage['locations'][-1]['waypoint_index'] = point
        stage['plan']['steps'].append(deepcopy(stage['plan']['steps'][-1]))
    via = [dict(offset_delta_m=[0., .01 * i, .02], orientation='preserve') for i in range(3)]
    out = build_direct_child(*args, revision(via=via))
    assert out['decision'] == 'prepared'
    assert len(out['stage']['plan']['steps']) == 10  # Nine move points and original OPEN.
    assert len(out['plan']['steps']) == 3
    exits = out['stage']['locations'][-5:]
    assert [p['waypoint_index'] for p in exits] == list(range(5))
    assert len({p['semantic_step_index'] for p in exits}) == 1


def test_mismatched_original_suffix_action_cannot_pass_as_parent_event():
    args = list(example())
    args[1]['plan']['steps'][2]['command'] = 'close'
    out = build_direct_child(*args, revision())
    assert out['decision'] == 'defer' and out['actions'] == 0


@pytest.mark.parametrize('fault', ['state', 'goal', 'prefix', 'zero_actions', 'location', 'conditions'])
def test_parent_validation_cannot_be_bypassed_by_direct_revision(fault):
    args = list(example())
    if fault == 'state': args[3]['position'][0] += .1
    if fault == 'goal':
        args[4]['original_goal'] = deepcopy(args[4]['original_goal'])
        args[4]['original_goal']['position'][0] += .1
    if fault == 'prefix': args[2]['steps'][0]['completed'] = False
    if fault == 'zero_actions': args[2]['steps'][-1]['result']['actions'] = 0
    if fault == 'location': args[2]['failed_location'] = {'changed':True}
    if fault == 'conditions': args[1]['conditions'][1] = {'kind':'new_visual_evidence_required'}
    out = build_direct_child(*args, revision())
    assert out['decision'] == 'defer' and out['actions'] == 0 and 'stage' not in out


def test_direct_revision_can_use_metadata_without_candidate_namespace():
    args = list(example())
    args[4].pop('candidate_manifest_sha256')
    assert build_direct_child(*args, revision())['decision'] == 'prepared'


def test_no_repair_plan_is_reported_as_an_executed_result():
    out = build_direct_child(*example(), revision())
    provenance = out['stage']['child_recovery']
    assert provenance['original_goal_converged'] is False
    assert provenance['parent_failure_receipt']['steps'][-1]['result']['converged'] is False
    assert provenance['original_failed_result_unchanged'] is True
    assert out['stage']['execution_receipts'] == []
