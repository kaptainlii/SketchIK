from copy import deepcopy
import json
from pathlib import Path
import pytest
from failure_packet import failure_context, request, current_reference_context, observed_motion_witness


def source():
    return dict(step=50,q=[0.]*7,position=[.1,.2,.3],quaternion_xyzw=[0.,0.,0.,1.],
        finger_joint_names=['f1','f2'],finger_joint_positions=[.01,-.01],gripper_command=-1.)


def case():
    state=source(); move=dict(primitive='move',target_id='cup',intent='Approach handle')
    plan=dict(source_step=20,subtask='Grasp cup handle',steps=[move,dict(primitive='set_gripper',target_id='cup',command='close')],
        hard_constraints=['Preserve grasp meaning'],preferences=[],object_goals=[],expected_effects=[])
    stage=dict(semantic_plan=deepcopy(plan),plan=deepcopy(plan),selections=[{'anchor':{'kind':'current_eef'}},{'command':'close'}],
        conditions=[{'kind':'always'},{'kind':'always'}],locations=[{'semantic_step_index':i,'waypoint_index':0,'grounding_source_step':20} for i in range(2)])
    goal=dict(position=[.1,.2,.29],quaternion_xyzw=[0.,0.,0.,1.])
    receipt=dict(commands_completed=False,source_step=50,failed_step_index=0,steps=[dict(expanded_step_index=0,
        primitive='move',parameters=goal,result=dict(converged=False,state=deepcopy(state),actions=80))])
    return plan,stage,receipt,state,dict(task='Place cup',objects=[dict(object_id='cup',description='Cup with handle',official_success=True)])


def test_failure_is_measured_execution_not_solver_or_collision_diagnosis():
    values=case(); before=deepcopy(values); ctx=failure_context(*values)
    assert values==before
    assert ctx['actual_stop']['reported_converged'] is False
    assert ctx['actual_stop']['measured_position_error_m']==pytest.approx(.01)
    assert ctx['actual_stop']['physical_cause']=='not_determined'
    assert ctx['complete_original_steps'][1]['status']=='NOT_DISPATCHED'
    assert ctx['actual_robot_state']['gripper_command']==-1.
    assert 'official_success' not in json.dumps(ctx)
    assert ctx['original_constraints']['hard_constraints']==['Preserve grasp meaning']


@pytest.mark.parametrize('change', ['successful','stale','result_stale','event_already_happened'])
def test_refuses_false_or_stale_failure(change):
    plan,stage,receipt,state,handoff=case()
    if change=='successful':receipt['steps'][0]['result']['converged']=True
    elif change=='stale':receipt['source_step']-=1
    elif change=='result_stale':receipt['steps'][0]['result']['state']['position'][2]+=.01
    else:receipt['steps'].append(dict(expanded_step_index=1,completed=True))
    with pytest.raises(ValueError):failure_context(plan,stage,receipt,state,handoff)


def test_request_shows_full_sequence_and_explicit_units():
    context=failure_context(*case())
    req=request(context,[dict(candidate_id='N1',pose=context['last_dispatched_absolute_goal'])],[])
    assert 'actual execution did not converge' in req['prompt']
    assert 'NOT_DISPATCHED' in req['prompt'] and 'Approach handle' in req['prompt']
    assert 'WORLD +Z' in req['prompt'] and 'local +X' in req['prompt']
    with pytest.raises(ValueError):request(context,[dict(candidate_id='same')]*2,[])


def test_current_reference_card_reuses_public_offsets_and_validity_without_truth():
    state=source()
    latest=dict(source_step=50,robot_state=deepcopy(state),official_success=True,
        geometry={'robot_gripper_geometry':{'source_step':50,'current_inner_jaw_gap_m':.024,
            'pad_centres_in_eef_tool_m':[[.02,0.,.05],[-.02,0.,.05]],'official_contact':True}},
        reference_geometry={'source_step':50,'held_reference_available':False,
            'references_at_current_orientation':{'pad_midpoint':{'offset_from_eef_world_m':[0.,0.,.05]}},
            'official_success':True},
        dimensions={'objects':{'cup':{'dimensions_valid':False,'object_dimensions_m':None,
            'dimension_invalidation_reason':'suspended','official_success':True}}},
        contact_warning={'reason':'measured_change'},held_claim='cup')
    before=deepcopy(latest)
    result=current_reference_context(latest,state)
    assert result['status']=='existing_same_stop_public_geometry'
    assert result['mechanical_hand']['current_inner_jaw_gap_m']==.024
    assert result['reference_geometry']['held_reference_available'] is False
    assert result['observed_object_dimensions']['cup']['dimensions_valid'] is False
    assert 'official_' not in json.dumps(result)
    assert 'rotate about EEF' in result['scope']
    assert latest==before


@pytest.mark.parametrize('change',['earlier_step','different_state','no_state','missing'])
def test_reference_card_does_not_present_stale_or_missing_geometry_as_current(change):
    state=source();latest=dict(source_step=50,robot_state=deepcopy(state))
    if change=='earlier_step':latest['source_step']-=1
    elif change=='different_state':latest['robot_state']['q'][0]=.01
    elif change=='no_state':del latest['robot_state']
    else:latest=None
    assert current_reference_context(latest,state)['status']=='current_public_geometry_unavailable'


def test_motion_witness_requires_the_actual_artifact_and_entry_not_a_collision_label():
    result={'compiled_motion_id':'original','tracking':{'source_step_start':20},
        'observed_trajectory_overlap':{'compiled_motion_id':'original','entry_step':20,
            'observation_id':'before','scope':'sampled observations only','official_contact':True,
            'parts_with_overlap':[{'part':'finger','part_role':'tool','first_sample_index':5,
                'observed_point_world_m':[.1,.2,.3],'observed_voxels':2,'official_contact':True}]}}
    before=deepcopy(result);out=observed_motion_witness(result)
    assert out['parts_with_overlap'][0]['observed_point_world_m']==[.1,.2,.3]
    assert out['physical_contact_cause_certified'] is False
    assert out['entry_step']==20 and 'held object' in out['meaning']
    assert 'official_' not in json.dumps(out) and result==before
    result['observed_trajectory_overlap']['compiled_motion_id']='other'
    assert observed_motion_witness(result)['status']=='no_matching_recorded_motion_witness'
    result['observed_trajectory_overlap']['compiled_motion_id']='original'
    result['observed_trajectory_overlap']['entry_step']=21
    assert observed_motion_witness(result)['status']=='no_matching_recorded_motion_witness'
