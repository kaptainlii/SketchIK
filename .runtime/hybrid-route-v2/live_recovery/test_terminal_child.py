from copy import deepcopy

import pytest

from child_stage import child_contract, digest
from terminal_child import build_terminal_child_stage
from test_child_stage import example


def case(gripper=1.):
    plan, stage, receipt, state, metadata = example(gripper)
    plan['hard_constraints'] = []
    stage['semantic_plan']['hard_constraints'] = []
    stage['plan']['hard_constraints'] = []
    receipt['steps'][1]['result']['position_error_m'] = .01
    return plan, stage, receipt, state, metadata


@pytest.mark.parametrize('gripper,command', [(1., 'open'), (-1., 'open')])
def test_sealed_before_selection_no_synthetic_move_or_gripper_event(gripper, command):
    args = case(gripper)
    plan, binding, receipt, state, metadata = args
    for step in (plan['steps'][1], binding['semantic_plan']['steps'][1], binding['plan']['steps'][2]):
        step['command'] = command
    binding['selections'][2] = {'command': command}
    before = deepcopy(args)
    out = build_terminal_child_stage(*args)
    assert out['decision'] == 'prepared' and args == before
    child = out['stage']
    assert child['semantic_plan'] == child['plan'] == out['plan']
    assert [x['primitive'] for x in out['plan']['steps']] == ['set_gripper', 'move']
    assert child['selections'] == binding['selections'][2:]
    assert child['conditions'] == binding['conditions'][2:]
    assert child['execution_receipts'] == []
    assert child['locations'][0]['original_expanded_step_index'] == 2
    assert child['locations'][0]['semantic_step_index'] == 0
    assert child['locations'][1]['grounding_source_step'] == binding['locations'][3]['grounding_source_step']
    assert child['selections'][1]['anchor']['kind'] == 'current_eef'
    assert 'resolved_pose' not in child['frozen_packets'][0]['nested']
    assert 'eef' not in child['frozen_packets'][0]
    p = child['child_recovery']
    assert p['parent_failure_receipt'] == receipt and p['original_goal_converged'] is False
    assert p['parent_failure_receipt']['steps'][1]['result']['position_error_m'] == .01
    assert p['measured_position_error_m'] == pytest.approx(.01)
    assert p['internal_indices'] == [] and p['requires_explicit_selection'] and p['acceptance_physical_steps']==0
    assert p['actual_source_state']['gripper_command'] == gripper
    assert p['frozen_child_contract_sha256'] == digest(child_contract(child))
    assert out['stage_sha256']==digest(child) and out['plan_sha256']==digest(out['plan'])
    assert build_terminal_child_stage(plan, binding, receipt, state, dict(metadata,candidate_id='C0')) == out


@pytest.mark.parametrize('index,condition', [(2, {'kind':'previous_motion_converged'}), (2, {}), (2, None),
                                            (3, {'kind':'previous_motion_converged'}),
                                            (3, {'kind':'check_contact'}), (3, {'kind':'always','require_contact':True})])
def test_cannot_consume_failed_convergence_or_unknown_condition(index, condition):
    args=case()
    args[1]['conditions'][index]=condition
    result=build_terminal_child_stage(*args)
    assert result['decision']=='defer' and result['actions']==0 and 'plan' not in result


def test_multiple_future_points_keep_semantic_group_and_actual_prerequisites():
    plan,binding,receipt,state,meta=case()
    for field in ('selections','locations','conditions','frozen_packets','cloud_views'):
        binding[field].append(deepcopy(binding[field][-1]))
    binding['plan']['steps'].append(deepcopy(binding['plan']['steps'][-1]))
    binding['locations'][-1]['waypoint_index']=1
    binding['selections'][-1]['offset_m']=[0.,0.,.2]
    binding['conditions'][-1]={'kind':'previous_motion_converged'}
    r=build_terminal_child_stage(plan,binding,receipt,state,meta)
    assert r['decision']=='prepared'
    assert len(r['plan']['steps'])==2 and len(r['stage']['plan']['steps'])==3
    assert [x['semantic_step_index'] for x in r['stage']['locations']]==[0,1,1]
    assert [x['waypoint_index'] for x in r['stage']['locations']]==[0,0,1]
    assert r['stage']['conditions'][-1]==binding['conditions'][-1]


def test_remaining_part_of_failed_semantic_move_keeps_original_waypoint_index():
    plan,binding,receipt,state,meta=case()
    for field in ('locations','selections','conditions','frozen_packets','cloud_views'):
        binding[field].insert(2,deepcopy(binding[field][1]))
    binding['locations'][2]['waypoint_index']=2
    binding['conditions'][2]={'kind':'always'}
    binding['plan']['steps'].insert(2,deepcopy(binding['plan']['steps'][1]))
    r=build_terminal_child_stage(plan,binding,receipt,state,meta)
    assert r['decision']=='prepared'
    assert r['stage']['locations'][0]['waypoint_index']==2
    assert r['stage']['locations'][0]['original_location']==binding['locations'][2]
    assert r['stage']['selections'][0]==binding['selections'][2]
    assert r['stage']['locations'][1]['semantic_step_index']==1


@pytest.mark.parametrize('fault', ['successful','stale','hard_constraint','bounded','grasp','no_suffix'])
def test_decline_never_produces_a_partial_child(fault):
    plan,binding,receipt,state,meta=case()
    if fault=='successful':receipt['commands_completed']=True
    if fault=='stale':state['step']+=1
    if fault=='hard_constraint':
        plan['hard_constraints']=[{'relation':'confirm contact before proceeding'}]
        binding['semantic_plan']=deepcopy(plan)
    if fault in ('bounded','grasp'):
        constraint=({'endpoint_slack':[{'waypoint_index':1,'max_position_m':.001}]}
                    if fault=='bounded' else {'grasp_pose_slack':{'max_position_m':.1}})
        for row in (plan['steps'][0],binding['semantic_plan']['steps'][0],*binding['plan']['steps'][:2]):
            row.update(deepcopy(constraint))
    if fault=='no_suffix':
        for key in ('locations','selections','conditions','frozen_packets','cloud_views'):
            binding[key]=binding[key][:2]
        binding['plan']['steps']=binding['plan']['steps'][:2]
    result=build_terminal_child_stage(plan,binding,receipt,state,meta)
    assert result['decision']=='defer' and result['actions']==0 and 'stage' not in result
    if fault=='hard_constraint':
        assert result['original_hard_constraints']==plan['hard_constraints']

@pytest.mark.parametrize('target, decision', [('item', 'defer'), (None, 'prepared')])
def test_close_before_new_move_cannot_seed_from_unverified_failed_parent(target, decision):
    plan, binding, receipt, state, meta = case(gripper=-1.)
    for step in (plan['steps'][1], binding['semantic_plan']['steps'][1], binding['plan']['steps'][2]):
        step.update(command='close', target_id=target)
    binding['selections'][2] = {'command': 'close'}
    # Old same-target grounding information or a caller claim cannot prove that
    # the failed final approach recorded a new binding at the stopped point.
    binding['frozen_packets'][2]['last_contact_binding'] = {'target_id': 'item'}
    meta['contact_binding_verified'] = True
    result = build_terminal_child_stage(plan, binding, receipt, state, meta)
    assert result['decision'] == decision
    if target is not None:
        assert 'verified contact binding' in result['reason'] and 'stage' not in result
    else:
        action = result['stage']['plan']['steps'][0]
        assert action['target_id'] is None and action['command'] == 'close'
        assert result['stage']['execution_receipts'] == []

@pytest.mark.parametrize('anchor,target,reference,decision', [
    ('current_eef','item','item','defer'), ('cloud_point','other','other','defer'),
    ('cloud_point','item','fixture','defer'), ('cloud_point','item','item','prepared'),
    ('image_point','item','item','prepared')])
def test_targeted_close_requires_new_identity_bearing_binding(anchor,target,reference,decision):
    plan, binding, receipt, state, meta = case(gripper=-1.)
    approach = deepcopy(plan['steps'][-1])
    approach.update(target_id=target, reference_target_id=reference)
    close = dict(primitive='set_gripper', target_id='item', command='close', intent='grasp item')
    plan['steps'][1:] = [approach, close]
    binding['semantic_plan'] = deepcopy(plan)
    binding['plan']['steps'][2:] = deepcopy([approach, close])
    binding['selections'][2] = deepcopy(binding['selections'][3])
    binding['selections'][2]['anchor'] = {'kind': anchor}
    binding['selections'][3] = {'command': 'close'}
    if anchor == 'cloud_point':
        binding['selections'][2]['anchor'].update(view_id='source', pixel_xy=[1, 2])
    if anchor == 'image_point':
        binding['selections'][2]['anchor'].update(observation_id='old', camera='agentview', pixel_xy=[1, 2])
    r = build_terminal_child_stage(plan, binding, receipt, state, meta)
    assert r['decision'] == decision
    if decision == 'prepared':
        assert r['stage']['plan']['steps'] == [approach, close]
        assert r['stage']['selections'] == binding['selections'][2:]
        assert r['stage']['execution_receipts'] == []
