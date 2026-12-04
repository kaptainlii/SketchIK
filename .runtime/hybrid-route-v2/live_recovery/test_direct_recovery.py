from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from direct_recovery import decode,request,DirectPoseProvider,remember_child_motion_failure
from sketchik.motion_record import seal_motion,source_state
from test_child_stage import example


@pytest.mark.parametrize('text',['{}','{"decision":"select","reason":"ID","candidate_id":"C0"}',
    '{"decision":"revise","reason":"move","edits":[]}',
    '{"decision":"defer","reason":"unknown","extra":true}',
    '{"decision":"revise","reason":"move","edits":[NaN]}'])
def test_direct_contract_never_accepts_id_selection_or_nonfinite_json(text):
    with pytest.raises(ValueError):decode(text)


def test_direct_request_contains_no_program_route_pool_or_task_recipe():
    context={'task':'original task','actual_stop':{'reason':'actual_motion_target_not_reached'}}
    result=request(context,[])
    assert result['reply_contract']=='direct_move_revision_v1'
    assert 'NOT choosing from program-generated routes'in result['prompt']
    assert 'WORLD direction vectors'in result['prompt']
    assert 'Tier-2'in result['prompt'] and 'offset_delta_m'in result['prompt']
    reply=decode(json.dumps(dict(decision='revise',reason='keep original interaction',edits=[dict(original_expanded_index=1,offset_delta_m=[0,0,0],orientation={'finger_direction':[0,1,0],'closing_axis':[1,0,0]})])))
    assert reply['edits'][0]['orientation']['finger_direction']==[0,1,0]


def provider_case():
    _,_,_,state,_=example()
    stage={'child_recovery':{'internal_indices':[0]},'selections':[{'position':[.1,.2,.29],'quaternion_xyzw':[0.,0.,0.,1.]}],'execution_receipts':[]}
    calls=[]
    robot=SimpleNamespace(state=lambda:deepcopy(state))
    def prepare(waypoints):
        calls.append(deepcopy(waypoints))
        return seal_motion(dict(source_state=source_state(state),executor_identity=id(executor),trajectory=[deepcopy(state['q'])]))
    executor=SimpleNamespace(robot=robot,prepare_motion=prepare)
    return stage,state,calls,DirectPoseProvider(executor,stage,state)


def test_direct_provider_compiles_at_actual_entry_and_blocks_suffix_until_complete(tmp_path):
    stage,state,calls,provider=provider_case()
    with pytest.raises(ValueError,match='suffix'):provider.prepare(stage,1,{'source_step':40},tmp_path)
    prepared=provider.prepare(stage,0,{'source_step':40},tmp_path)
    assert calls==[[stage['selections'][0]]]and state['step']==40
    artifact=prepared['compiled']['compiled_motion']
    assert prepared['complete']({'converged':True,'state':deepcopy(state)},artifact,state)
    assert provider.prepare(stage,1,{'source_step':40},tmp_path)is None
    with pytest.raises(ValueError,match='consumed'):provider.prepare(stage,0,{'source_step':40},tmp_path)


def test_direct_provider_stale_or_changed_child_rejected_before_compilation(tmp_path):
    stage,state,calls,provider=provider_case();state['q'][0]=.01
    with pytest.raises(ValueError,match='entrance'):provider.prepare(stage,0,{'source_step':40},tmp_path)
    assert calls==[]
    stage,state,calls,provider=provider_case();stage['selections'][0]['position'][0]+=.01
    with pytest.raises(ValueError,match='changed'):provider.prepare(stage,0,{'source_step':40},tmp_path)
    assert calls==[]


def test_failed_direct_pose_never_unblocks_original_gripper_suffix(tmp_path):
    stage,state,calls,provider=provider_case();prepared=provider.prepare(stage,0,{'source_step':40},tmp_path)
    assert not prepared['complete']({'converged':False,'state':deepcopy(state)},prepared['compiled']['compiled_motion'],state)
    with pytest.raises(ValueError,match='suffix'):provider.prepare(stage,1,{'source_step':40},tmp_path)


def test_t3_stagnant_guard_uses_actual_child_goal_and_preserves_parent_history():
    from sketchik.step_recovery import repeats_stalled_goal
    _, _, parent, state, _ = example()
    original = deepcopy(parent)
    goal = {'position': [.12, .2, .3], 'quaternion_xyzw': [0., 0., 0., 1.]}
    result = dict(actions=12, converged=False, state=deepcopy(state),
                  motion_progress={'recent_progress':False}, continuation_goal=deepcopy(goal))
    receipt = {'steps':[{'parameters':deepcopy(goal), 'result':result}]}
    before = deepcopy(receipt)
    hub = SimpleNamespace(single_last_motion_failure={'original_parent':parent})
    remember_child_motion_failure(hub, receipt)
    assert repeats_stalled_goal(hub.single_last_motion_failure, {'audit':{'compiled_pose':goal}}, state)
    assert hub.single_last_motion_failure['original_absolute_goal'] == goal
    assert parent == original and receipt == before
    result['motion_progress']['recent_progress'] = True
    assert hub.single_last_motion_failure['actual_motion']['motion_progress']['recent_progress'] is False


@pytest.mark.parametrize('result', [{}, {'converged':False,'actions':0},
    {'converged':True,'actions':3}, {'converged':False,'actions':12,'verified_landing_at_stop':True}])
def test_t3_does_not_relabel_compile_rejection_or_completed_effect_as_real_stagnation(result):
    parent = {'parent_failure':'unchanged'}
    hub = SimpleNamespace(single_last_motion_failure=deepcopy(parent))
    goal = {'position':[.1,.2,.3], 'quaternion_xyzw':[0.,0.,0.,1.]}
    remember_child_motion_failure(hub, {'steps':[{'parameters':goal, 'result':deepcopy(result)}]})
    assert hub.single_last_motion_failure == parent


def test_direct_coordinator_strips_only_transport_metadata_and_never_searches_candidates(tmp_path,monkeypatch):
    import direct_recovery
    plan,stage,receipt,state,_=example();original=deepcopy((plan,stage,receipt))
    robot=SimpleNamespace(state=lambda:deepcopy(state),steps=40,done=False)
    def observe():
        folder=tmp_path/'observations/stopped';folder.mkdir(parents=True,exist_ok=True)
        for cam in ('agentview','robot0_eye_in_hand'):
            for ext in ('png','npz'):(folder/f'{cam}.{ext}').write_bytes(b'original frame')
        return {'source_step':40,'observation_id':'stopped'},[]
    hub=SimpleNamespace(robot=robot,run=tmp_path,observe=observe,executor=object(),emit=lambda e:None)
    grounder=SimpleNamespace(handoff={'task':'original task','objects':[]})
    revisions=[];started=[];finished=[]
    def choose(req,folder,ids):
        assert ids==[]and req['reply_contract']=='direct_move_revision_v1'
        revision=dict(decision='revise',reason='preserve the original interaction',edits=[dict(
            original_expanded_index=1,offset_delta_m=[0,0,.01],orientation='preserve')])
        revisions.append(deepcopy(revision))
        return {**revision,'input_tokens':5000,'generation_s':4.,'generation_attempted':True}
    def execute(hub,grounder,plan,batch,*,frozen_binding):
        assert isinstance(grounder.experimental_step_provider,DirectPoseProvider)
        assert frozen_binding['child_recovery']['revision']==revisions[0]
        assert frozen_binding['selections'][0]['position']==[.1,.2,.3]
        return {'commands_completed':True,'source_step':40,'steps':[]}
    monkeypatch.setattr(direct_recovery,'execute_sketch',execute)
    artifacts=SimpleNamespace(begin_execution=lambda *a,**k:started.append((a,k)),
        finish_execution=finished.append,interrupt_execution=lambda e:pytest.fail(str(e)))
    result=direct_recovery.DirectCoordinator(choose=choose)(hub=hub,grounder=grounder,
        artifacts=artifacts,parent_plan=plan,parent_stage=stage,parent_receipt=receipt,batch=2)
    assert result['stage']['child_recovery']['revision']==revisions[0]
    assert len(started)==len(finished)==1 and (plan,stage,receipt)==original
    assert not hasattr(grounder,'experimental_step_provider')
    assert not list(tmp_path.rglob('proposals'))
