"""Pure archive robot-FK tests; no robot.step/model requests/scene simulator."""
from pathlib import Path
from copy import deepcopy
import importlib.util,json,tempfile
import numpy as np
import pytest
from proposals import generate,_ranking_key,coverage_order,BASE,util,ns
from sketchik.primitives import MotionExecutor
from sketchik.motion_record import record_digest,validate_motion

FIXTURE=BASE/'nullspace-task3-v1/inputs/512'

@pytest.mark.parametrize('count,boundary',[(1,0),(2,1),(53,36),(161,144)])
def test_inspection_order_checks_both_phases_without_changing_commands(count,boundary):
 order=coverage_order(count,boundary)
 assert sorted(order)==list(range(count)) and len(set(order))==count
 assert order[:len(set([0,boundary,count-1]))]==list(dict.fromkeys([0,boundary,count-1]))

def test_partial_coverage_never_scores_as_safe_zero():
 complete={'candidate_id':'complete','phase1_native_commands':150,'route_summary':{'status':'complete','max_new_points_any_moving_part':30,'max_baseline_separation_worsening_m':.01}}
 partial={'candidate_id':'partial','phase1_native_commands':1,'route_summary':{'status':'unknown_incomplete_audit','max_new_points_any_moving_part':None,'max_baseline_separation_worsening_m':None}}
 assert _ranking_key(complete)<_ranking_key(partial)

def test_archive_FK_empty_template_source_restore_and_exact_arrays(tmp_path):
 if not FIXTURE.exists():pytest.skip('Archived public robot/RGBD fixture unavailable')
 executor=MotionExecutor(util.FrozenRobot(FIXTURE));state=executor.robot.state();util.configuration(executor.ik,state);before=executor.ik.data.qpos.copy();fk=executor.ik._site_pose()
 def forbidden(*a,**kw):raise AssertionError('No seed solve or physical command allowed')
 executor.ik.solve=forbidden;executor.robot.step=forbidden
 goal={k:deepcopy(state[k])for k in ['position','quaternion_xyzw']}
 manifest,rows=generate(executor,state,goal,FIXTURE,[],tmp_path/'proposals',max_nodes=6,numerical_budget_s=2)
 assert len(rows)==6 and manifest['held_reference_points']==0 and manifest['held_identity_verified']is False
 assert len(manifest['shown_rows'])==2 and set(manifest['program_ranking'])=={'Nm06','Np06'}
 assert manifest['complete_audit_ids']and manifest['original_goal']==goal
 assert np.array_equal(before,executor.ik.data.qpos)and all(np.array_equal(a,b)for a,b in zip(fk,executor.ik._site_pose()))
 assert len({record_digest(r['phase1_qnodes'])for r in manifest['shown_rows']})==2
 for row in rows:
  if row['requested_node']>6:assert row['status']=='unknown_requested_nodes_unavailable';continue
  native=json.loads(Path(row['phase1_native_file']).read_text());validate_motion(native,state,id(executor))
  assert native['planned']['continuation_nodes_sha256']==row['phase1_nodes_sha256']==record_digest(row['phase1_qnodes'])
  assert native['planned']['continuous_joint_nodes']==row['phase1_qnodes']
  assert row['selected_metadata']['expected_trajectory_sha256']==record_digest(native['trajectory'])
  assert native['planned']['maximum_native_EEF_drift_m']<=.0005
  assert row['route_summary']['status']=='complete'and row['route_summary']['checked_configurations']==row['route_summary']['required_configurations']
  evidence=json.loads(Path(row['route_evidence_file']).read_text())['reports']
  assert set(next(iter(evidence[0]['parts'].values())))=={'current_observed_ownership_unknown','near_template_ownership_unknown','source_robot_or_contact_unknown'}
  prediction=json.loads(Path(row['phase2_prediction_file']).read_text());assert prediction['dispatchable']is False and prediction['original_goal_UNCHANGED']==goal
  # Exercise the actual finite provider's zero-action admission boundary.
  from native_provider import NativeProvider
  provider=NativeProvider(executor,manifest,row['candidate_id'],Path(row['phase1_native_file']).read_bytes(),state,expected_manifest_sha256=record_digest(manifest),compile_self_motion=ns.compile_self_motion,actual_hold_guard=ns.actual_hold_guard,phase_complete=ns.phase_complete,compile_actual_approach=forbidden,approach_complete=forbidden,on_actual_pre=forbidden)
  assert provider.candidate['candidate_id']==row['candidate_id']
 assert all(r['candidate_id']in manifest['program_ranking']for r in manifest['shown_rows'])
 assert manifest['physical_steps']==manifest['model_calls']==0
 with pytest.raises(FileExistsError):generate(executor,state,goal,FIXTURE,[],tmp_path/'proposals',max_nodes=6)

def test_source_or_offset_mismatch_fails_before_any_compilation(tmp_path):
 if not FIXTURE.exists():pytest.skip('Archived public robot fixture unavailable')
 executor=MotionExecutor(util.FrozenRobot(FIXTURE));state=executor.robot.state();goal={k:state[k]for k in ['position','quaternion_xyzw']};wrong=deepcopy(state);wrong['step']+=1
 with pytest.raises(ValueError,match='entrance'):generate(executor,wrong,goal,FIXTURE,None,tmp_path/'wrong')
 with pytest.raises(ValueError,match='offset'):generate(executor,state,goal,FIXTURE,None,tmp_path/'offset',depth_sample_offset_px=[float('nan'),0])
 assert not(tmp_path/'wrong').exists()and not(tmp_path/'offset').exists()
