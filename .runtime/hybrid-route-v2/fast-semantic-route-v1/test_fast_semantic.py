from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from fast_semantic import FastSemanticCoordinator, shown_pair, previews
from sketchik.motion_record import source_state
from sketchik.primitives import MotionExecutor
from proposals import BASE, util

FIXTURE = BASE/'nullspace-task3-v1/inputs/512'

def test_shown_pair_never_duplicates_nearby_same_direction():
    m = dict(candidates=[dict(candidate_id='a',direction=1),dict(candidate_id='b',direction=1),
        dict(candidate_id='c',direction=-1)],program_ranking=['a','b','c'])
    assert shown_pair(m)==['a','c']
    assert m['program_ranking']==['a','b','c']
    assert shown_pair(dict(candidates=[],program_ranking=[]))==[]

def test_visuals_are_predictions_and_restore_native_FK_without_robot_commands(tmp_path):
    if not FIXTURE.exists():pytest.skip('Archive missing')
    executor=MotionExecutor(util.FrozenRobot(FIXTURE))
    state=executor.robot.state()
    util.configuration(executor.ik,state)
    before=executor.ik.data.qpos.copy()
    before_fk=executor.ik._site_pose()
    def forbidden(*a,**kw):raise AssertionError('No physics or seed IK permitted')
    executor.robot.step=forbidden
    executor.ik.solve=forbidden
    shifted=np.array(state['q']);shifted[0]+=.02
    images=previews(executor,state,FIXTURE,[dict(candidate_id='one',pre_q=state['q']),
        dict(candidate_id='two',pre_q=shifted.tolist())],tmp_path/'previews')
    assert len(images)==2
    from PIL import Image
    assert all(Image.open(row['path']).size==(1024,554) for row in images)
    assert all('hypothesis' in row['label'] for row in images)
    assert np.array_equal(before,executor.ik.data.qpos)
    assert all(np.array_equal(a,b)for a,b in zip(before_fk,executor.ik._site_pose()))
    assert source_state(executor.robot.state())==source_state(state)

def test_fast_generator_retains_full_goal_and_partial_evidence_uncertainty(tmp_path):
    if not FIXTURE.exists():pytest.skip('Archive missing')
    executor=MotionExecutor(util.FrozenRobot(FIXTURE));state=executor.robot.state()
    util.configuration(executor.ik,state)
    goal={key:deepcopy(state[key])for key in ('position','quaternion_xyzw')}
    def forbidden(*a,**kw):raise AssertionError('No physical command or seed solve')
    executor.robot.step=forbidden;executor.ik.solve=forbidden
    obj=FastSemanticCoordinator(worker=tmp_path/'not-started')
    manifest,rows=obj.generate_two(executor,state,goal,FIXTURE,[],tmp_path/'generated')
    assert 1<=len(manifest['display_candidate_ids'])<=2
    assert all(row['original_goal']==goal for row in manifest['shown_rows'])
    assert manifest['original_goal']==goal and manifest['physical_steps']==0
    assert manifest['fast_semantic']['extra_OPEN_or_early_release_authorization']is False
    for row in manifest['shown_rows']:
        report=row['route_summary']
        if report['metrics_are_lower_bounds']:
            assert report['max_new_points_any_moving_part']is None
    assert obj.extra_images

def test_selector_preserves_original_request_and_only_adds_labeled_hypotheses(tmp_path):
    obj=FastSemanticCoordinator(worker=tmp_path/'missing')
    req=dict(prompt='Original full sketch',images=[dict(path='current',label='actual')])
    old=deepcopy(req)
    obj.extra_images=[dict(path='predicted',label='hypothesis')]
    seen=[]
    obj.native_choice=lambda request,folder,ids:seen.append((request,ids)) or dict(decision='defer',reason='example')
    assert obj.choose_two(req,tmp_path,['a'])['decision']=='defer'
    assert req==old
    assert seen[0][0]['images'][0]==old['images'][0]
    assert len(seen[0][0]['images'])==2
    with pytest.raises(ValueError):obj.choose_two(req,tmp_path,['a','b','c'])
