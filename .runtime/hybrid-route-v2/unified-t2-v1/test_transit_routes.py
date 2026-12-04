from copy import deepcopy
from pathlib import Path
import json
from types import SimpleNamespace
import numpy as np
import pytest
from transit_routes import route_waypoints,prepare,generate
from t2_choice_candidates import FrozenRobot,configuration
from sketchik.primitives import MotionExecutor
from sketchik.motion_record import source_state,seal_motion


def test_detour_leaves_final_full_pose_unchanged_and_keeps_original_expression():
    source={'position':[0.,0.,0.],'quaternion_xyzw':[0.,0.,0.,1.]}
    goal={'position':[.1,.2,.3],'quaternion_xyzw':[1.,0.,0.,0.]}
    original=deepcopy(goal)
    points=route_waypoints(source,goal,[0.,0.,.08])
    assert len(points)==3 and points[-1]==original and goal==original
    assert points[0]['quaternion_xyzw']==source['quaternion_xyzw']
    assert points[1]['quaternion_xyzw']==goal['quaternion_xyzw']
    points[-1]['position'][0]+=1
    assert goal==original


def test_archive_source_exact_native_array_and_mutation_rejection(tmp_path):
    fixture=Path(__file__).resolve().parents[1]/'nullspace-task3-v1/inputs/512'
    if not fixture.exists():pytest.skip('Public archive fixture missing')
    executor=MotionExecutor(FrozenRobot(fixture));state=executor.robot.state()
    configuration(executor.ik,state);before=executor.ik.data.qpos.copy()
    goal={k:deepcopy(state[k]) for k in ('position','quaternion_xyzw')}
    manifest,rows=generate(executor,state,goal,fixture,[],tmp_path/'generated',budget_s=1.,audit_s=.2)
    assert manifest['physical_steps']==manifest['model_calls']==0
    assert np.array_equal(before,executor.ik.data.qpos)
    # Independently seal an exact zero-distance native move for admission tests;
    # availability of large detours in this fixture is not assumed.
    native=executor.prepare_motion([goal])
    path=tmp_path/'selected.json';path.write_text(json.dumps(native))
    from sketchik.motion_record import record_digest
    row=dict(compiled_motion_file=str(path),artifact_id=native['artifact_id'],original_goal=goal,
        source_state_sha256=record_digest(source_state(state)))
    accepted=prepare(executor,state,row)
    assert accepted['compiled']['compiled_motion']==native
    moved=deepcopy(state);moved['q'][0]+=.01
    with pytest.raises(ValueError,match='source changed'):prepare(executor,moved,row)
    native['trajectory'][0][0]+=.1;path.write_text(json.dumps(native))
    with pytest.raises(ValueError):prepare(executor,state,row)


def test_selected_detour_with_changed_final_goal_is_never_dispatched(tmp_path):
    from sketchik.motion_record import record_digest
    state=dict(step=1,q=[0.]*7,position=[0.]*3,quaternion_xyzw=[0.,0.,0.,1.],
        finger_joint_names=['a','b'],finger_joint_positions=[0.,0.],gripper_command=1.)
    executor=object();native=seal_motion(dict(version=1,executor_identity=id(executor),
        source_state=source_state(state),trajectory=[[0.]*7],settle_steps=0,
        planned=dict(target_position=[.1,0.,0.],target_quaternion_xyzw=[0.,0.,0.,1.],gripper_command=1.)))
    path=tmp_path/'native.json';path.write_text(json.dumps(native))
    row=dict(compiled_motion_file=str(path),artifact_id=native['artifact_id'],
        source_state_sha256=record_digest(source_state(state)),
        original_goal=dict(position=[0.,0.,0.],quaternion_xyzw=[0.,0.,0.,1.]))
    with pytest.raises(ValueError,match='goal or gripper'):prepare(executor,state,row)


def test_archived_large_reorientation_compiles_exact_endpoints_without_cartesian_rotation_assumption():
    from transit_routes import compile_recontact
    from scipy.spatial.transform import Rotation
    from sketchik.motion_record import validate_motion
    archive=Path('/media/wsqlab/Expansion/wsqlab_home/sketchik-artifacts')
    fixture=archive/'frozen-push-object-goal-2326-20261201-v10'
    original=archive/'fresh-task3-campus-unified-push-goal-20261201-v2/trial/final_observation'
    if not(fixture/'exact-entrance.json').exists():pytest.skip('Public archived large-rotation source unavailable')
    state=json.loads((fixture/'exact-entrance.json').read_text())
    meta=json.loads((original/'metadata.json').read_text());xml=(original/'robot_only.xml').read_text()
    robot=SimpleNamespace(joint_names=meta['joint_names'],site=meta['eef_site'],
        steps=state['step'],max_steps=9000,done=False,state=lambda:deepcopy(state),
        robot=SimpleNamespace(robot_model=SimpleNamespace(get_xml=lambda:xml)))
    robot.step=lambda *a:(_ for _ in ()).throw(AssertionError('No physics'))
    executor=MotionExecutor(robot);configuration(executor.ik,state);before=executor.ik.data.qpos.copy()
    rows=json.loads((fixture/'t2/contact-posture-requests.json').read_text())
    row=next(row for row in rows if row['candidate_id']=='F0')
    native=compile_recontact(executor,row['waypoints'],budget_s=2.)
    validate_motion(native,state,id(executor))
    assert native['planned']['intermediate_EEF_line_or_Slerp_preserved']is False
    assert native['planned']['waypoints']==row['waypoints']
    assert np.array_equal(before,executor.ik.data.qpos)
    for index,goal in zip(native['planned']['native_phase_end_indices'],row['waypoints']):
        position,rotation=executor.ik.fk(native['trajectory'][index])
        assert np.linalg.norm(position-goal['position'])<.0005
        assert (Rotation.from_matrix(rotation)*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude()<np.deg2rad(.5)
    configuration(executor.ik,state)
