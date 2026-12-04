from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
from push_recovery import contact_candidates,finger_surface_samples


def test_recontact_changes_tilt_but_keeps_same_measured_pad_contact_footprint():
    state={'step':12,'position':[.0,0.,1.],'quaternion_xyzw':[0.,0.,0.,1.]}
    geometry={'source_step':12,'pad_centres_in_eef_tool_m':[[.01,0.,0.],[-.01,0.,0.]]}
    relation={'outward_normal_world':[-1.,0.,0.],'initial_outer_patch_world_m':[.012,0.,1.],
        'signed_offset_m':.08,'initial_signed_offset_m':.08}
    # Plane coordinates are (Y,Z); outward normal is -X.
    reference={'basis':np.array([[0.,0.,-1.],[1.,0.,0.],[0.,1.,0.]]),
        'outer_xy':np.array([[0.,1.],[.01,1.],[0.,1.01]])}
    points=np.array([[.012,0.,1.],[.012,.001,1.],[.012,-.001,1.]])
    candidates=contact_candidates(state,geometry,relation,reference,points)
    assert len(candidates)==8
    for row in candidates:
        assert len(row['waypoints'])==3
        end=row['waypoints'][-1]
        actual_pad=np.asarray(end['position'])+Rotation.from_quat(end['quaternion_xyzw']).apply(
            geometry['pad_centres_in_eef_tool_m'][row['contact_pad_index']])
        assert np.allclose(actual_pad,row['contact_world_m'])
        assert np.isclose(actual_pad[0],.011)
    stale=deepcopy(geometry);stale['source_step']=11
    assert contact_candidates(state,stale,relation,reference,points)==[]
    reference['outer_xy']+=1.
    assert contact_candidates(state,geometry,relation,reference,points)==[]


def test_contact_relief_is_not_flattened_onto_the_progress_reference_plane():
    state={'step':1,'position':[-.03,0.,1.],'quaternion_xyzw':[0.,0.,0.,1.]}
    geometry={'source_step':1,'pad_centres_in_eef_tool_m':[[.01,0.,0.],[-.01,0.,0.]]}
    relation={'outward_normal_world':[-1.,0.,0.],'initial_outer_patch_world_m':[.012,0.,1.],
        'signed_offset_m':.08,'initial_signed_offset_m':.08}
    reference={'basis':np.array([[0.,0.,-1.],[1.,0.,0.],[0.,1.,0.]]),
        'outer_xy':np.array([[0.,1.],[.01,1.],[0.,1.01]])}
    points=np.array([[-.018,0.,1.],[-.018,.001,1.],[-.018,-.001,1.]])
    candidates=contact_candidates(state,geometry,relation,reference,points)
    assert candidates and np.isclose(candidates[0]['contact_world_m'][0],-.019)
    assert not contact_candidates(state,geometry,relation,reference,[])


def test_contact_samples_use_only_known_finger_collision_surfaces():
    model=SimpleNamespace(ngeom=3,geom_contype=[1,1,1],geom_conaffinity=[1,1,1],
        jnt_bodyid=[1,2],body_parentid=[0,0,0,0],geom_bodyid=[1,3,2],
        geom_type=[6,6,6],geom_size=np.ones((3,3))*.01,
        joint=lambda name:SimpleNamespace(id={'finger_a':0,'finger_b':1}[name]),
        geom=lambda index:SimpleNamespace(name=['finger_a_box','nonfinger_geometry','finger_b_box'][index]))
    data=SimpleNamespace(geom_xpos=np.zeros((3,3)),geom_xmat=np.tile(np.eye(3).ravel(),(3,1)))
    rows=finger_surface_samples(SimpleNamespace(model=model,data=data),np.zeros(3),np.eye(3),
        {'finger_joint_names':['finger_a','finger_b']})
    assert rows and {r['geometry_name']for r in rows}=={'finger_a_box','finger_b_box'}
    assert all(np.isclose(np.max(abs(np.asarray(r['point']))),.01)for r in rows)


def test_t2_does_not_query_twice_without_a_new_actual_stop(tmp_path,monkeypatch):
    import push_recovery as module
    calls=[];robot=SimpleNamespace(steps=10,done=False,state=lambda:{'position':[0.,0.,0.]})
    hub=SimpleNamespace(robot=robot,observe=lambda:({},[]))
    def attempt(controller,**kw):
        calls.append(kw);return {'decision':'return_A','reason':'no candidate','_retry_posture':True}
    monkeypatch.setattr(module,'_attempt',attempt)
    answer=module.run(None,hub=hub,push_monitor=SimpleNamespace(origin=np.zeros(3),axis=np.array([0.,1.,0.])),
        grounder=None,run_phase=lambda *a:None,folder=tmp_path/'t2')
    assert len(calls)==1 and answer=={'decision':'return_A','reason':'no candidate'}


def test_one_actual_failed_continuation_gets_new_images_and_at_most_one_posture_choice(tmp_path,monkeypatch):
    import push_recovery as module
    calls=[];robot=SimpleNamespace(steps=10,done=False,state=lambda:{'position':[0.,.01,0.]})
    hub=SimpleNamespace(robot=robot,observe=lambda:({'source_step':robot.steps},[]))
    def attempt(controller,**kw):
        calls.append(kw);robot.steps+=1
        if len(calls)==1:return {'decision':'return_A','reason':'actual straight attempt stalled',
            '_retry_posture':True,'_minimum_used_axial':.02,'_last_compiled':{},'_last_output':{'state':'actual'}}
        assert kw['skip_straight']and kw['minimum_used_axial']==.02
        assert kw['failure']['previous_actual_T2_strategy']=='S0'
        assert kw['description']['source_step']==11
        return {'decision':'return_A','reason':'posture failed','_retry_posture':True}
    monkeypatch.setattr(module,'_attempt',attempt)
    answer=module.run(None,hub=hub,push_monitor=SimpleNamespace(origin=np.zeros(3),axis=np.array([0.,1.,0.])),
        grounder=None,run_phase=lambda *a:None,folder=tmp_path/'t2')
    assert len(calls)==2 and answer=={'decision':'return_A','reason':'posture failed'}


def test_real_failed_posture_gets_only_one_new_source_choice_without_reoffering_it(tmp_path,monkeypatch):
    import push_recovery as module
    calls=[];robot=SimpleNamespace(steps=10,done=False,state=lambda:{'position':[0.,.01,0.]})
    hub=SimpleNamespace(robot=robot,observe=lambda:({'source_step':robot.steps},[]))
    def attempt(controller,**kw):
        calls.append(kw);robot.steps+=1
        if len(calls)==1:return {'decision':'return_A','reason':'actual P2 then push stalled',
            '_retry_posture':True,'_selected_strategy':'P2','_minimum_used_axial':.02,
            '_last_compiled':{},'_last_output':{'state':'actual'}}
        assert kw['excluded_candidate_ids']==['P2']
        assert kw['failure']['previous_actual_T2_strategy']=='P2'
        assert kw['description']['source_step']==11
        return {'decision':'return_A','reason':'second strategy failed','_retry_posture':True}
    monkeypatch.setattr(module,'_attempt',attempt)
    answer=module.run(None,hub=hub,push_monitor=SimpleNamespace(origin=np.zeros(3),axis=np.array([0.,1.,0.])),
        grounder=None,run_phase=lambda *a:None,folder=tmp_path/'t2')
    assert len(calls)==2 and answer=={'decision':'return_A','reason':'second strategy failed'}


def test_numeric_family_ranking_keeps_different_recovery_strategies_visible():
    from push_recovery import diverse_routes
    rows=[dict(candidate_id=x)for x in ['P0','P1','P2','F0','S0','F1']]
    assert [r['candidate_id']for r in diverse_routes(rows)]==['P0','F0','S0']
    assert [r['candidate_id']for r in diverse_routes(rows[:2])]==['P0','P1']
