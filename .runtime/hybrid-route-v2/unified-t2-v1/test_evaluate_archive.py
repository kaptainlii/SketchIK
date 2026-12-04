import json
from evaluate_archive import action_boundaries


def test_private_evaluation_boundaries_come_only_from_actual_results(tmp_path):
    folder=tmp_path/'agent_public/receipts';folder.mkdir(parents=True)
    steps=[
        {'primitive':'set_gripper','parameters':{'command':'open'},'source_step':100,'result':{'step':100}},
        {'primitive':'move','source_step':110,'result':{'linear_push':{'status':'surface_stalled'}}},
        {'primitive':'set_gripper','parameters':{'command':'open'},'source_step':120,'result':None},
        {'primitive':'set_gripper','parameters':{'command':'close'},'source_step':130,'result':{'step':130}},
        {'primitive':'move','source_step':140,'result':{'converged':False}},
        {'primitive':'release','result':{'step':150}},
    ]
    (folder/'sketch_001.json').write_text(json.dumps({'receipt':{'steps':steps}}))
    result=action_boundaries(tmp_path)
    assert set(result)=={100,110}
    assert result[100][0]['label']=='after_actual_open'
    assert result[110][0]['label']=='after_measured_push_surface_stalled'
