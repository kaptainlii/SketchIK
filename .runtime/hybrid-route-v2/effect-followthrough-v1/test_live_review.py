import json
import numpy as np
from live_review import compact_held_reference


def test_actual_native_reference_drops_point_arrays_without_faking_freshness():
    raw={'object_id':'held','source_step':5,'reference_id':'original','grasp_epoch':2,'relation_revision':0,
        'validity':'active','eef_xyz_m':np.zeros((100000,3)),
        'visible_support':{'status':'supported','testable_points':np.int64(30),'support_fraction':np.float64(.9),
                           'private_frame':np.eye(4)}}
    value=compact_held_reference(raw)
    assert value['source_step']==5 and value['reference_id']=='original'
    assert 'reference_available'not in value and 'eef_xyz_m'not in value
    assert 'private_frame'not in value['visible_support']
    assert json.loads(json.dumps(value))==value and len(json.dumps(value))<500
    assert raw['eef_xyz_m'].shape==(100000,3)


def test_current_action_without_open_is_not_given_a_placement_release_question():
    from effect_followthrough import review_request
    action={'primitive':'move','target_id':'part','intent':'Finish current articulated motion'}
    proposal={'original_current_action':action,'current_semantic_step_index':0,'source_step':42}
    plan={'steps':[action],'hard_constraints':[]}
    req=review_request(proposal,plan,[],'Background task includes an earlier placement')
    assert 'releasing HERE'not in req['prompt']
    assert 'earlier subtask effects'in req['prompt']and 'no original later actions'in req['prompt']
    plan['steps'].append({'primitive':'set_gripper','command':'open','target_id':'part','intent':'Release'})
    assert 'releasing HERE'in review_request(proposal,plan,[],'Background task')['prompt']
