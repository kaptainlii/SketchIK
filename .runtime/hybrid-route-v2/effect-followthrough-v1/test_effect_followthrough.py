from copy import deepcopy
from types import SimpleNamespace
import pytest

from child_stage import digest,child_contract
from test_child_stage import example
from effect_followthrough import prepare_effect_followthrough,bind_assessment,EffectFollowthroughProvider


def case():
    plan,stage,receipt,state,metadata=example()
    for value in (plan,stage['semantic_plan'],stage['plan']):value['hard_constraints']=[]
    held={'source_step':state['step'],'object_id':'item','reference_available':True,'validity':'active',
          'reference_id':'original-template','grasp_epoch':2,'relation_revision':0,'visible_support':{'status':'supported'}}
    return plan,stage,receipt,state,metadata,held


def proposal(args):return prepare_effect_followthrough(*args[:5],held_reference=args[5])


def test_direct_suffix_keeps_old_failure_and_inserts_no_move():
    args=case();before=deepcopy(args);p=proposal(args)
    assert p['decision']=='prepared'and args==before and p['requires_effect_review']is True
    assert p['current_semantic_step_index']==args[1]['locations'][args[2]['failed_step_index']]['semantic_step_index']
    child=p['stage'];proof=child['child_recovery']
    assert child['selections']==args[1]['selections'][2:]
    assert child['conditions']==args[1]['conditions'][2:]
    assert child['plan']['steps'][0]['primitive']=='set_gripper'
    assert proof['internal_indices']==[] and proof['acceptance_physical_steps']==0
    assert p['plan']==child['semantic_plan']
    assert p['plan']['steps']==args[0]['steps'][1:]
    assert proof['original_goal_converged']is False
    assert proof['parent_failure_receipt']==args[2]
    assert child['selections'][-1]['anchor']=={'kind':'current_eef'}
    assert 'position'not in child['selections'][-1]


def test_leading_numeric_dependency_is_explicit_semantic_authorization():
    args=case();args[1]['conditions'][2]={'kind':'previous_motion_converged'}
    p=proposal(args);assert p['decision']=='prepared'
    assert p['stage']['conditions']==[{'kind':'always'},{'kind':'always'}]
    proof=p['stage']['child_recovery']
    assert proof['requires_actual_new_target_convergence_before_suffix']is False
    assert proof['condition_interpretations'][0]['original_effective_kind']=='previous_motion_converged'
    assert proof['parent_failure_receipt']['steps'][-1]['result']['converged']is False
    assert p['stage']['execution_receipts']==[]


def test_remaining_waypoint_of_same_action_is_explicitly_superseded_not_fake_executed():
    args=case();stage=args[1]
    for key in ('locations','selections','conditions','frozen_packets','cloud_views'):
        stage[key].insert(2,deepcopy(stage[key][1]))
    stage['locations'][2]['waypoint_index']=2
    stage['plan']['steps'].insert(2,deepcopy(stage['plan']['steps'][1]))
    p=proposal(args);assert p['decision']=='prepared'
    assert p['superseded_same_action_indices']==[2]
    assert p['stage']['child_recovery']['superseded_undispatched_same_semantic_indices']==[2]
    assert [x['original_expanded_step_index']for x in p['stage']['locations']]==[3,4]
    assert len(p['stage']['selections'])==2 and p['stage']['execution_receipts']==[]


def test_no_original_suffix_never_invents_withdrawal_or_whole_task_success():
    args=case();plan,stage,receipt,state,meta,held=args
    plan['steps']=plan['steps'][:1];stage['semantic_plan']=deepcopy(plan)
    stage['plan']['steps']=stage['plan']['steps'][:2]
    for k in ('locations','selections','conditions','frozen_packets','cloud_views'):stage[k]=stage[k][:2]
    p=proposal(args);assert p['decision']=='review_only'and p['actions']==0 and 'stage'not in p
    r=bind_assessment(p,'{"effect":"sufficient","reason":"observed effect"}',state)
    assert r['decision']=='review_for_same_A'and r['actions']==0
    assert r['original_goal_converged']is False and r['whole_task_success_certified']is False


@pytest.mark.parametrize('change', ['hard','owner','close','condition','stale'])
def test_unknown_or_changed_prerequisites_never_produce_a_child(change):
    args=case()
    if change=='hard':args[0]['hard_constraints']=['do not release'];args[1]['semantic_plan']=deepcopy(args[0])
    if change=='owner':args[5]['object_id']='other'
    if change=='close':
        for v in (args[0]['steps'][1],args[1]['semantic_plan']['steps'][1],args[1]['plan']['steps'][2]):v['command']='close'
    if change=='condition':args[1]['conditions'][2]={'kind':'identity_confirmed'}
    if change=='stale':args[4]['source_state_sha256']='wrong'
    p=proposal(args);assert p['decision']=='defer'and p['actions']==0 and 'stage'not in p


def test_paused_object_coordinates_are_not_required_for_actual_EEF_open_and_EEF_exit():
    args=case();args[5]['validity']='suspended';args[5]['reference_available']=False
    p=proposal(args);assert p['decision']=='prepared'
    assert 'new_target'not in p and p['stage']['plan']['steps'][0]['command']=='open'
    assert p['holding_evidence']['validity']=='suspended'
    assert p['requires_effect_review']is True and p['current_effect_program_certified']is False


def test_retained_held_coordinate_before_release_needs_current_active_geometry():
    args=case();stage=args[1];plan=args[0]
    extra=deepcopy(plan['steps'][0]);extra['intent']='Retained next carried move'
    plan['steps'].insert(1,extra);stage['semantic_plan']=deepcopy(plan)
    stage['plan']['steps'].insert(2,deepcopy(extra))
    for k in ('locations','selections','conditions','frozen_packets','cloud_views'):
        stage[k].insert(2,deepcopy(stage[k][1]))
    stage['locations'][2].update(semantic_step_index=1,waypoint_index=0)
    for loc in stage['locations'][3:]:loc['semantic_step_index']+=1
    args[5]['validity']='suspended';args[5]['reference_available']=False
    p=proposal(args);assert p['decision']=='defer'and 'holding premise'in p['reason']


def test_held_coordinate_after_open_is_not_rebound_from_an_old_template():
    args=case();args[1]['selections'][-1]['reference']='held_bottom'
    p=proposal(args);assert p['decision']=='defer'and 'survive the original OPEN'in p['reason']


@pytest.mark.parametrize('text',['{"effect":"unknown","reason":"occluded"}','{"effect":"incomplete","reason":"outside region"}',
                               '{"effect":"sufficient","reason":"x","extra":true}','{"effect":"sufficient","reason":""}'])
def test_no_sufficient_strict_assessment_no_selection(text):
    args=case();r=bind_assessment(proposal(args),text,args[3])
    assert r['decision']=='defer'and r['actions']==0 and 'stage'not in r


def test_model_selection_is_source_bound_and_provider_rejects_unreviewed_or_tampered_stage():
    args=case();p=proposal(args);executor=SimpleNamespace(robot=SimpleNamespace(state=lambda:deepcopy(args[3])))
    with pytest.raises(ValueError):EffectFollowthroughProvider(executor,p,args[3])
    selected=bind_assessment(p,'{"effect":"sufficient","reason":"visible intended region"}',args[3])
    assert selected['decision']=='selected_experimental_child'
    provider=EffectFollowthroughProvider(executor,selected,args[3]);assert provider.next_index==0
    assert selected['stage']['child_recovery']['frozen_child_contract_sha256']==digest(child_contract(selected['stage']))
    changed=deepcopy(args[3]);changed['q'][0]+=.001
    assert bind_assessment(p,'{"effect":"sufficient","reason":"visible"}',changed)['decision']=='defer'
    # Re-instantiating a provider after any physical step must not turn the
    # accepted old source into a new release authority, even if pose is equal.
    next_source=deepcopy(args[3]);next_source['step']+=1
    later=SimpleNamespace(robot=SimpleNamespace(state=lambda:deepcopy(next_source)))
    with pytest.raises(ValueError):EffectFollowthroughProvider(later,selected,next_source)
    selected['stage']['selections'][-1]['offset_m'][2]=99.
    with pytest.raises(ValueError):EffectFollowthroughProvider(executor,selected,args[3])


def test_provider_gates_normal_compiler_without_calling_IK_or_dispatch():
    args=case();selected=bind_assessment(proposal(args),'{"effect":"sufficient","reason":"visible region"}',args[3])
    executor=SimpleNamespace(robot=SimpleNamespace(state=lambda:deepcopy(args[3])))
    provider=EffectFollowthroughProvider(executor,selected,args[3]);stage=selected['stage']
    assert provider.prepare(stage,0,{'source_step':args[3]['step']},None)is None
    assert provider.next_index==1 and stage['execution_receipts']==[]
    with pytest.raises(ValueError):provider.prepare(stage,0,{'source_step':args[3]['step']},None)
    stage['execution_receipts'].append({'primitive':'set_gripper','completed':True})
    assert provider.prepare(stage,1,{'source_step':args[3]['step']},None)is None


def test_provider_rejects_mid_sequence_edit_or_failed_suffix():
    args=case();selected=bind_assessment(proposal(args),'{"effect":"sufficient","reason":"visible region"}',args[3])
    executor=SimpleNamespace(robot=SimpleNamespace(state=lambda:deepcopy(args[3])))
    for fault in ('edit','failure','contact_failure'):
        provider=EffectFollowthroughProvider(executor,selected,args[3]);stage=deepcopy(selected['stage'])
        provider.prepare(stage,0,{'source_step':args[3]['step']},None)
        if fault=='edit':stage['selections'][1]['offset_m'][0]=1.
        elif fault=='failure':stage['execution_receipts'].append({'completed':False})
        else:stage['execution_receipts'].append({'completed':True,'recovery_failure':{'failure_stage':'grasp_contact'}})
        with pytest.raises(ValueError):provider.prepare(stage,1,{'source_step':args[3]['step']},None)


def test_implicit_open_dependency_is_not_lost_by_slicing_into_index_zero():
    args=case();args[1]['conditions'][2]=None
    p=proposal(args);assert p['decision']=='prepared'
    proof=p['stage']['child_recovery'];change=proof['condition_interpretations'][0]
    assert change['original_condition']is None and change['original_effective_kind']=='previous_motion_converged'
    assert p['stage']['conditions'][0]=={'kind':'always'}


def test_later_motion_dependencies_stay_numeric_after_an_accepted_effect():
    args=case();stage=args[1];stage['conditions'][-1]={'kind':'previous_motion_converged'}
    for field in ('locations','selections','conditions','frozen_packets','cloud_views'):
        stage[field].append(deepcopy(stage[field][-1]))
    stage['locations'][-1]['waypoint_index']=1
    stage['plan']['steps'].append(deepcopy(stage['plan']['steps'][-1]))
    p=proposal(args);assert p['decision']=='prepared'
    assert p['stage']['conditions']==[{'kind':'always'},{'kind':'always'},{'kind':'previous_motion_converged'}]
    assert len(p['stage']['child_recovery']['condition_interpretations'])==1
    assert [x['semantic_step_index']for x in p['stage']['locations']]==[0,1,1]


def test_explicit_original_endpoint_bounds_are_not_relaxed_by_effect_acceptance():
    args=case()
    bound=[{'waypoint_index':1,'max_position_m':.001,'max_rotation_deg':0.}]
    args[0]['steps'][0]['endpoint_slack']=bound;args[1]['semantic_plan']=deepcopy(args[0])
    for step in args[1]['plan']['steps'][:2]:step['endpoint_slack']=deepcopy(bound)
    p=proposal(args);assert p['decision']=='defer'and 'explicit waypoint bounds'in p['reason']


def test_bridge_records_child_executes_original_suffix_once_and_releases_provider(tmp_path,monkeypatch):
    from effect_followthrough import execute_selected_followthrough
    import sketchik.task_execution as execution
    args=case();before=deepcopy(args)
    selected=bind_assessment(proposal(args),'{"effect":"sufficient","reason":"visible intended region"}',args[3])
    state=deepcopy(args[3]);calls=[]
    hub=SimpleNamespace(executor=SimpleNamespace(robot=SimpleNamespace(state=lambda:deepcopy(state))))
    grounder=SimpleNamespace()
    artifacts=SimpleNamespace(begin_execution=lambda *a,**k:calls.append(('begin',k)),
        finish_execution=lambda r:calls.append(('finish',deepcopy(r))),interrupt_execution=lambda e:calls.append(('interrupt',str(e))))
    def execute(h,g,plan,index,*,frozen_binding):
        assert g.experimental_step_provider.prepare(frozen_binding,0,{'source_step':state['step']},tmp_path)is None
        assert [s['primitive']for s in frozen_binding['plan']['steps']]==['set_gripper','move']
        assert frozen_binding['plan']['steps'][0]['command']=='open'
        calls.append(('execute_original_suffix',plan['steps']))
        return {'commands_completed':True,'steps':[]}
    monkeypatch.setattr(execution,'execute_sketch',execute)
    result=execute_selected_followthrough(hub,grounder,artifacts,selected,2)
    assert [x[0]for x in calls]==['begin','execute_original_suffix','finish']
    assert result['receipt']['effect_followthrough']['retained_suffix_completed']is True
    assert result['receipt']['effect_followthrough']['original_goal_converged']is False
    assert result['receipt']['effect_followthrough']['acceptance_move_inserted']is False
    assert not hasattr(grounder,'experimental_step_provider') and args==before
    with pytest.raises(ValueError):execute_selected_followthrough(hub,grounder,artifacts,selected,3)


def test_bridge_interruption_is_preserved_without_replay(tmp_path,monkeypatch):
    from effect_followthrough import execute_selected_followthrough
    import sketchik.task_execution as execution
    args=case();selected=bind_assessment(proposal(args),'{"effect":"sufficient","reason":"visible region"}',args[3])
    hub=SimpleNamespace(executor=SimpleNamespace(robot=SimpleNamespace(state=lambda:deepcopy(args[3]))))
    grounder=SimpleNamespace();calls=[]
    artifacts=SimpleNamespace(begin_execution=lambda *a,**k:None,
        finish_execution=lambda r:calls.append('finish'),interrupt_execution=lambda e:calls.append(type(e).__name__))
    def execute(*a,**kw):raise RuntimeError('actual executor interrupted')
    monkeypatch.setattr(execution,'execute_sketch',execute)
    with pytest.raises(RuntimeError):execute_selected_followthrough(hub,grounder,artifacts,selected,2)
    assert calls==['RuntimeError'] and not hasattr(grounder,'experimental_step_provider')
    with pytest.raises(ValueError):execute_selected_followthrough(hub,grounder,artifacts,selected,3)


def test_normal_run_step_first_dispatch_is_open_and_withdraw_binds_after_open(tmp_path):
    """Real run_step control flow with a recording executor, no simulator/model."""
    from sketchik.step_recovery import run_step
    args=case();selected=bind_assessment(proposal(args),'{"effect":"sufficient","reason":"visible intended region"}',args[3])
    stage=deepcopy(selected['stage']);state=deepcopy(args[3]);calls=[]
    robot=SimpleNamespace(steps=state['step'],done=False,max_steps=1000)
    robot.state=lambda:{**deepcopy(state),'step':robot.steps}
    def observe():return {'source_step':robot.steps,'observation_id':str(robot.steps),'state':robot.state()},[]
    def open_gripper(**params):
        calls.append(('open',deepcopy(params)));robot.steps+=1;state['gripper_command']=-1.
        state['position'][2]+=.001  # Simulated measured drift; later EEF is not prebound.
        return {'actions':1,'state':robot.state()}
    def move(**params):
        calls.append(('withdraw',deepcopy(params)));robot.steps+=1
        return {'converged':True,'actions':1,'state':robot.state()}
    executor=SimpleNamespace(robot=robot,set_gripper=open_gripper,move=move)
    hub=SimpleNamespace(robot=robot,executor=executor,observe=observe,emit=lambda e:None)
    class Grounder:
        def compile_step(self,stage,index,description,folder):
            step=stage['plan']['steps'][index]
            if step['primitive']=='set_gripper':params={'command':'open'}
            else:
                assert stage['selections'][index]['anchor']=={'kind':'current_eef'}
                params={'position':[v+d for v,d in zip(robot.state()['position'],stage['selections'][index]['offset_m'])],
                        'quaternion_xyzw':robot.state()['quaternion_xyzw']}
            return {'parameters':params,'audit':{}}
    g=Grounder();g.experimental_step_provider=EffectFollowthroughProvider(executor,selected,args[3])
    for index in range(len(stage['plan']['steps'])):
        result=run_step(hub,g,stage,index,*observe(),tmp_path/str(index))
        assert 'failure'not in result
        stage['execution_receipts'].append({'completed':True,'primitive':stage['plan']['steps'][index]['primitive'],
            'result':result['output']})
    assert [x[0]for x in calls]==['open','withdraw']
    assert calls[-1][1]['position'][2]==pytest.approx(args[3]['position'][2]+.001+.13)
    assert args[2]['steps'][-1]['result']['converged']is False
