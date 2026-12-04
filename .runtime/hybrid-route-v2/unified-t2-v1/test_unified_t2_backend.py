from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import json
import pytest
import unified_t2 as module
from test_child_stage import example


def setup(tmp_path,monkeypatch,selected='C0',routes=False):
    plan,stage,parent,state,meta=example()
    for p in (plan,stage['semantic_plan'],stage['plan']):p['hard_constraints']=[]
    hub=SimpleNamespace(run=tmp_path,robot=SimpleNamespace(state=lambda:deepcopy(state)),executor=object(),carried_surface_reference=None)
    def snapshot(hub,state,folder):
        folder=Path(folder);(folder/'source-native').mkdir(parents=True)
        for camera in ('agentview','robot0_eye_in_hand'):(folder/'source-native'/(camera+'.png')).write_bytes(b'actual fixture image')
        return {'fixture':str(folder),'observation_id':'current'}
    monkeypatch.setattr(module,'snapshot',snapshot)
    calls=[]
    manifest={'display_candidate_ids':['N0']if routes else[],'shown_rows':[{'candidate_id':'N0','kind':'native'}]if routes else[]}
    row={'candidate_id':'N0','phase1_native_file':str(tmp_path/'native.json')};(tmp_path/'native.json').write_bytes(b'sealed fixture bytes')
    backend=SimpleNamespace(extra_images=[],generate=lambda *a,**kw:(deepcopy(manifest),[row]if routes else[]))
    def choose(request,folder,ids):
        calls.append(('model',ids));assert len(ids)==len(set(ids))and len(ids)<=3
        assert 'current' in request['prompt'].lower()
        return {'decision':'select','candidate_id':selected,'reason':'Visible interaction preserved','model':'gpt-4o','provider':'campus','request_sha256':'sealed-request'}
    controller=module.UnifiedT2(backend,choose=choose)
    kw={'hub':hub,'grounder':SimpleNamespace(),'stage':stage,'index':1,'description':{},
        'compiled':{'parameters':meta['original_goal']},'output':parent['steps'][-1]['result'],
        'failure':{'failure_stage':'motion','executed':True},'recovery':[],
        'folder':tmp_path/'t2','run_phase':lambda *a:(_ for _ in ()).throw(AssertionError('No motion expected'))}
    return controller,kw,calls,state


def test_one_model_decision_has_a_single_consumption_current_effect_bridge(tmp_path,monkeypatch):
    c,kw,calls,state=setup(tmp_path,monkeypatch)
    result=c(**kw);assert result['decision']=='accept_current'and len(calls)==1
    token={'failed_expanded_index':1,'token_sha256':'fresh-original-boundary'}
    args=dict(hub=kw['hub'],stage=kw['stage'],outputs=[],failed_receipt={},token=token,folder=tmp_path)
    accepted=c.effect_review(**args)
    assert accepted['effect']=='sufficient'and accepted['review_token_sha256']==token['token_sha256']
    assert c.effect_review(**args)['effect']=='unknown'and len(calls)==1


def test_same_move_suffix_is_preserved_by_one_source_bound_decision(tmp_path,monkeypatch):
    c,kw,calls,state=setup(tmp_path,monkeypatch,selected='C2')
    stage=kw['stage']
    stage['plan']['steps'].insert(2,deepcopy(stage['plan']['steps'][1]))
    for name in ('locations','selections','conditions','frozen_packets','cloud_views'):
        stage[name].insert(2,deepcopy(stage[name][1]))
    stage['locations'][2]['waypoint_index']+=1
    answer=c(**kw)
    assert answer['decision']=='accept_current'and calls==[('model',['C0','C2'])]
    token={'failed_expanded_index':1,'token_sha256':'source-bound'}
    proof=c.effect_review(hub=kw['hub'],stage=stage,outputs=[],failed_receipt={},token=token,folder=tmp_path)
    assert proof['resume_from_expanded_index']==2 and proof['effect']=='sufficient'


def test_a_suffix_candidate_cannot_jump_across_a_gripper_event(tmp_path,monkeypatch):
    c,kw,calls,state=setup(tmp_path,monkeypatch)
    assert module.original_suffix_proposals(kw['stage'],1,state,kw['compiled']['parameters'])=={}


def test_pending_targeted_close_never_offers_current_pose_as_a_completed_grasp(tmp_path,monkeypatch):
    c,kw,calls,state=setup(tmp_path,monkeypatch)
    kw['stage']['plan']['steps'][2]['command']='close'
    result=c(**kw);assert result['decision']=='return_A'and calls==[]


@pytest.mark.parametrize('suffix',['none','move'])
def test_a_bare_failed_approach_cannot_be_accepted_because_the_plan_is_unchanged(tmp_path,monkeypatch,suffix):
    c,kw,calls,state=setup(tmp_path,monkeypatch)
    if suffix=='none':kw['stage']['plan']['steps']=kw['stage']['plan']['steps'][:2]
    else:kw['stage']['plan']['steps'][2]['primitive']='move'
    result=c(**kw)
    assert result['decision']=='return_A'and calls==[]


def test_native_repair_uses_same_two_existing_phases_without_original_suffix_replay(tmp_path,monkeypatch):
    c,kw,calls,state=setup(tmp_path,monkeypatch,'N0',True);phases=[]
    class Provider:
        def __init__(self,*args,**kwargs):pass
        def prepare(self,stage,index,description,folder):
            assert len(stage['plan']['steps'])==2 and stage['child_recovery']['internal_indices']==[0,1]
            phases.append(index);return {'phase':index}
    monkeypatch.setattr(module,'NativeProvider',Provider)
    kw['run_phase']=lambda proposal,label:{'complete':True,'output':{'converged':True}}
    result=c(**kw)
    assert result['decision']=='repaired'and phases==[0,1]and len(calls)==1


def test_partial_native_repair_never_runs_the_later_phase(tmp_path,monkeypatch):
    c,kw,calls,state=setup(tmp_path,monkeypatch,'N0',True);phases=[]
    class Provider:
        def __init__(self,*args,**kwargs):pass
        def prepare(self,stage,index,description,folder):phases.append(index);return {'phase':index}
    monkeypatch.setattr(module,'NativeProvider',Provider)
    kw['run_phase']=lambda proposal,label:{'complete':False,'output':{'converged':False}}
    result=c(**kw);assert result['decision']=='return_A'and phases==[0]and len(calls)==1
