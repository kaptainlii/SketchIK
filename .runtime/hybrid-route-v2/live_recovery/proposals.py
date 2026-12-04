"""Online, finite full-pose self-motion proposals. No action/model/GT access.

generate returns (manifest, rows). All requests remain in rows, including
numerical/time unknowns. Only manifest['shown_rows'] (at most three) is for B.
The phase1 native artifact binds this real entrance; phase2 is a prediction and
MUST be recomputed at its future real entrance. No collision veto is added.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys,time
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

BASE=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(BASE),str(BASE.parents[1]/'src')]
import t2_choice_candidates as util
from t2_choice_candidates_v2 import summarize
from conservative_evidence import ConservativeEvidence as Evidence
from cpu_math import blas_scope,blas_control
from sketchik.kinematics import joint_trajectory
from sketchik.motion_record import source_state,record_digest,validate_motion,seal_motion

# Candidate compilation and actual dispatch share these same loaded functions.
import numerics as connector
ns=connector.ns

def _write(path,value):
 Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _array_hash(array):return hashlib.sha256(np.asarray(array,dtype=np.float64).tobytes()).hexdigest()

def coverage_order(count,phase_boundary):
 """Check entry, phase boundary and goal before progressively filling gaps.

 Every native index is retained exactly once. A time-limited audit therefore
 observes both phases, rather than only a prefix of the preconfiguration.
 This changes inspection order, never the actual command order or coverage claim.
 """
 if type(count)is not int or count<1:raise ValueError('Positive native configuration count required')
 if type(phase_boundary)is not int or not 0<=phase_boundary<count:raise ValueError('Actual phase boundary index required')
 seeds=list(dict.fromkeys([0,phase_boundary,count-1]));result=seeds.copy()
 ordered=sorted(seeds);gaps=deque(zip(ordered,ordered[1:]))
 while gaps:
  left,right=gaps.popleft()
  if right-left<=1:continue
  middle=(left+right)//2;result.append(middle)
  gaps.extend([(left,middle),(middle,right)])
 return result

def _ranking_key(row):
 risk=row.get('route_summary',{});complete=risk.get('status')=='complete'
 # Incomplete counts are lower bounds; they can never outrank a complete audit
 # simply because fewer configurations were checked. None never becomes zero.
 return (0 if complete else 1,
         risk.get('max_new_points_any_moving_part',float('inf'))if complete else float('inf'),
         risk.get('max_baseline_separation_worsening_m',float('inf'))if complete else float('inf'),
         row.get('phase1_native_commands',0)+row.get('phase2_native_commands',0),
         row['candidate_id'])

def generate(executor,state,original_goal,fixture,held_xyz,out,*,depth_sample_offset_px=None,max_nodes=24,spatial_step_m=.004,numerical_budget_s=2,audit_budget_s=40.):
 """Make six finite numeric requests; restore complete IK qpos/FK/fingers.

 fixture contains source-native dual PNG/NPZ and public source_state.json.
 held_xyz is an EEF-frame template (possibly empty); its existence never proves
 object identity or current holding validity. Optional ray offsets may be one
 [dx,dy] pair or an explicit camera->pair mapping; None is legacy sampling.
 numerical_budget_s bounds trace+phase compilation/connect (individual native
 compilation is not interruptible); observation audit has its own explicit
 finite time budget. Partial audit is unknown, never a zero-risk result.
 """
 began=time.perf_counter();fixture=Path(fixture);out=Path(out)
 if not np.isfinite(numerical_budget_s)or numerical_budget_s<=0:raise ValueError('Positive finite numerical budget required')
 if not np.isfinite(audit_budget_s)or not 0<audit_budget_s<=120:raise ValueError('Explicit finite audit budget within120s required')
 if not np.isfinite(spatial_step_m)or spatial_step_m<=0:raise ValueError('Positive finite observation sampling step required')
 if type(max_nodes)is not int or not 1<=max_nodes<=200:raise ValueError('Invalid finite node budget')
 def offset_value(value):
  if value is None:return None
  array=np.asarray(value,float)
  if array.shape!=(2,)or not np.isfinite(array).all():raise ValueError('Depth sample offset must be finite [dx,dy]')
  return array.tolist()
 depth_sample_offset_px={k:offset_value(v)for k,v in depth_sample_offset_px.items()}if isinstance(depth_sample_offset_px,dict)else offset_value(depth_sample_offset_px)
 state=deepcopy(state);goal={k:deepcopy(original_goal[k])for k in ['position','quaternion_xyzw']}
 if np.asarray(goal['position']).shape!=(3,)or np.asarray(goal['quaternion_xyzw']).shape!=(4,)or not np.isfinite(np.r_[goal['position'],goal['quaternion_xyzw']]).all():raise ValueError('Finite complete original goal required')
 if abs(np.linalg.norm(goal['quaternion_xyzw'])-1)>1e-5:raise ValueError('Original quaternion must already be normalized')
 held=np.asarray(held_xyz if held_xyz is not None else [],float)
 if held.size==0:held=np.empty((0,3),float)
 if held.ndim!=2 or held.shape[1]!=3 or not np.isfinite(held).all():raise ValueError('Finite EEF-frame held points required, or empty')
 if source_state(executor.robot.state())!=source_state(state):raise ValueError('Actual executor entrance differs from requested source')
 if (fixture/'source_state.json').exists()and record_digest(json.loads((fixture/'source_state.json').read_text()))!=record_digest(state):raise ValueError('Fixture public source state differs')
 if (out/'manifest.json').exists()or(out/'selection-policy.json').exists():raise FileExistsError('Refuse to overwrite proposal generation')
 out.mkdir(parents=True,exist_ok=True);sourcehash=record_digest(state);nativehash=record_digest(source_state(state));audit_budget=float(audit_budget_s)
 policy={'registered_before_generation':True,'source_state_sha256':sourcehash,'source_step':state['step'],'candidate_request_nodes':[6,12,24],'directions':[-1,1],'ranking':'Complete numerical+route audits first; ordinary ownership-unknown maximum new points on any moving part, then persistent baseline worsening, then total native commands, then original candidate ID. Partial audit unknowns follow and are never scored as zero.','contact_policy':'Soft evidence only; no overlap rejection. Source model/contact and held-near groups retained separately, never asserted independent static obstacles.','display':'At most three numerically connected proposals in program rank, fixed source-SHA shuffle for presentation. Unknown coverage explicitly shown.','numerical_budget_s':numerical_budget_s,'numerical_deadline_scope':'trace, compile phase1, connect phase2; one native compilation cannot be preempted','audit_budget_s':audit_budget,'depth_sample_offset_px':depth_sample_offset_px,'phase2_dispatchable':False}
 policy['audit_inspection_order']='entry, phase boundary, goal, then breadth-first gap filling; all native indices required for complete'
 policy['audit_backend']='ConservativeEvidence; float64 far-outside prefilter using six existing planes, original complete convex predicate at boundaries; exact-q reports; BLAS thread scope1'
 policy['blas_control']=blas_control()
 _write(out/'selection-policy.json',policy);_write(out/'source_state.json',state);_write(out/'original-goal.json',deepcopy(original_goal))
 modules=[Path(__file__),Path(__file__).parent/'fast_evidence.py',Path(__file__).parent/'conservative_evidence.py',Path(__file__).parent/'cpu_math.py',BASE/'nullspace_repair.py',Path(connector.__file__),BASE/'t2_choice_candidates_v2.py',BASE/'t2_choice_candidates.py']
 inputs=[p for p in [fixture/'source_state.json',fixture/'metadata.json',fixture/'robot_only.xml']if p.exists()]
 inputs.extend(fixture/'source-native'/f'{cam}.{ext}'for cam in ['agentview','robot0_eye_in_hand']for ext in ['png','npz'])
 _write(out/'input-provenance.json',{'source_state_sha256':sourcehash,'native_source_state_sha256':nativehash,'source_step':state['step'],'input_file_sha256':{str(p.resolve()):_sha(p)for p in inputs},'module_file_sha256':{str(p.resolve()):_sha(p)for p in modules},'held_template_canonical_sha256':record_digest(held.tolist()),'held_template_points':len(held),'held_identity_verified':False,'depth_sample_offset_px':depth_sample_offset_px,'profile_binding':'Caller must bind explicit offset to its validated profile; no profile is selected or fitted here.','no_model_or_physical_actions':True})
 ik=executor.ik;before=ik.data.qpos.copy();before_fk=ik._site_pose();rows=[];commands={};numerical_started=time.perf_counter();deadline=numerical_started+numerical_budget_s
 with util.restore(ik),blas_scope():
  util.configuration(ik,state)
  trace=ns.trace_self_motion(ik,state['q'],spatial_step_m=spatial_step_m,max_nodes=max_nodes,budget_s=max(.001,(deadline-time.perf_counter())*.5));_write(out/'trace.json',trace)
  branches={b['direction']:b for b in trace['branches']}
  for direction in [-1,1]:
   branch=branches[direction]
   for n in [6,12,24]:
    cid=f"N{'m'if direction<0 else'p'}{n:02d}";row={'candidate_id':cid,'original_candidate_id':cid,'direction':direction,'requested_node':n,'available_nodes':len(branch['nodes']),'trace_termination':branch['termination'],'pose':deepcopy(goal),'original_goal':deepcopy(original_goal),'source_state_sha256':sourcehash,'kind':'full_EEF_preserving_nullspace_preconfiguration_then_original_goal','family':'continuous_same_EEF_joint_preconfiguration','phase2_dispatchable':False,'actual_phase1_boundary_must_recompile':True};rows.append(row)
    if len(branch['nodes'])<n:row.update(status='unknown_requested_nodes_unavailable',unknown_reason=branch['termination']);continue
    qnodes=[x['q']for x in branch['nodes'][:n]];nodeshash=record_digest(qnodes);row.update(phase1_qnodes=qnodes,phase1_nodes_sha256=nodeshash)
    _write(out/f'{cid}-nodes.json',{'source_state_sha256':sourcehash,'direction':direction,'nodes':branch['nodes'][:n],'qnodes_sha256':nodeshash})
    if time.perf_counter()>=deadline:row.update(status='unknown_numerical_budget',unknown_reason='Not compiled before global numerical deadline');continue
    try:
     artifact=ns.compile_self_motion(executor,qnodes,expected_source=state,expected_nodes_sha256=nodeshash)
     # Provider admission needs original continuous nodes alongside the exact
     # commands. Add metadata and renew native seal without changing one q.
     artifact['planned']['continuous_joint_nodes']=deepcopy(qnodes)
     artifact=seal_motion({k:v for k,v in artifact.items()if k!='artifact_id'});validate_motion(artifact,state,id(executor))
    except (ValueError,RuntimeError)as error:row.update(status='numerically_unavailable_phase1',unknown_reason=str(error));continue
    path=out/f'{cid}-phase1-native.json';_write(path,artifact);row.update(phase1_native_file=str(path.resolve()),phase1_native_file_sha256=_sha(path),phase1_file_sha256=_sha(path),compiled_motion_file=str(path.resolve()),compiled_file_sha256=_sha(path),artifact_id=artifact.get('artifact_id'),phase1_array_sha256=_array_hash(artifact['trajectory']),phase1_trajectory_sha256=record_digest(artifact['trajectory']),phase1_native_commands=len(artifact['trajectory']),phase1_settle_steps=artifact['settle_steps'],phase1_maximum_native_EEF_drift_m=artifact['planned']['maximum_native_EEF_drift_m'],phase1_maximum_native_EEF_rotation_rad=artifact['planned']['maximum_native_EEF_rotation_rad'],pre_q=qnodes[-1],joint_target_final=qnodes[-1])
    if time.perf_counter()>=deadline:row.update(status='unknown_numerical_budget',unknown_reason='Phase2 not connected before global deadline');continue
    util.configuration(ik,state,qnodes[-1])
    try:connection=connector.connect(ik,qnodes[-1],goal,deadline,cell=spatial_step_m)
    except (ValueError,np.linalg.LinAlgError)as error:row.update(status='unknown_phase2_connection',unknown_reason=str(error));continue
    row['phase2_connection']=connection
    if connection['status']!='connected':row.update(status='unknown_phase2_connection',unknown_reason=connection['status']);continue
    q2=[x['q']for x in connection['nodes']];trajectory=joint_trajectory(np.asarray(qnodes[-1]),np.asarray(q2));trajectory[-1]=q2[-1]
    if not np.isfinite(trajectory).all()or np.any(trajectory<ik.lower)or np.any(trajectory>ik.upper):row.update(status='numerically_unavailable_phase2',unknown_reason='Nonfinite or joint-limit-invalid predicted commands');continue
    prediction={'dispatchable':False,'source_is_actual':False,'actual_phase1_boundary_must_recompile':True,'original_source_state_sha256':sourcehash,'predicted_pre_q':qnodes[-1],'finger_state_assumption':state['finger_joint_positions'],'original_goal_UNCHANGED':goal,'trajectory':trajectory.tolist(),'joint_nodes':connection['nodes'],'settle_steps':80,'method':'bounded least-norm Cartesian/Slerp projection subtargets with native JOINT interpolation between; predicted entrance only'};p=out/f'{cid}-phase2-PREDICTION-NOT-DISPATCHABLE.json';_write(p,prediction);commands[cid]=np.vstack([state['q'],artifact['trajectory'],trajectory]);row.update(status='compiled_phase1_connected_phase2_prediction',phase2_prediction_file=str(p.resolve()),phase2_file_sha256=_sha(p),phase2_array_sha256=_array_hash(trajectory),phase2_native_commands=len(trajectory),phase2_predicted_settle_steps=80,trajectory_steps=len(artifact['trajectory'])+len(trajectory),goal_q=q2[-1])
  numerical_wall=time.perf_counter()-numerical_started;audit_started=time.perf_counter();audit_deadline=audit_started+audit_budget;e=None;evidence_error=None
  if commands:
   try:e=Evidence(ik,state,fixture,held,depth_sample_offset_px=depth_sample_offset_px)
   except (ValueError,RuntimeError,OSError)as error:evidence_error=str(error)
  if e is not None:
   np.savez_compressed(out/'observed-points.npz',world_xyz_m=e.points,group=e.groups);_write(out/'observed-point-IDs.json',{'source_step':state['step'],'pixel_ids':e.ids,'groups':e.group_names,'depth_sample_offsets':e.depth_sample_offsets,'all_groups_retained':True})
  # Round-robin command audits prevent direction/file ordering from consuming
  # the entire budget before another numerical proposal receives any evidence.
  reports={cid:[]for cid in commands};active=list(commands)
  orders={cid:coverage_order(len(array),next(r['phase1_native_commands']for r in rows if r['candidate_id']==cid))for cid,array in commands.items()}
  while active and e is not None and time.perf_counter()<audit_deadline:
   for cid in list(active):
    if time.perf_counter()>=audit_deadline:break
    i=orders[cid][len(reports[cid])];reports[cid].append(dict(command_index=i,**e.compare(commands[cid][i])))
    if len(reports[cid])==len(commands[cid]):active.remove(cid)
  for row in rows:
   cid=row['candidate_id']
   if cid not in commands:continue
   data=sorted(reports[cid],key=lambda item:item['command_index']);complete=len(data)==len(commands[cid]);summary=summarize(data)if data else {}
   row['route_summary']={'status':'complete'if complete else'unknown_incomplete_audit','checked_configurations':len(data),'required_configurations':len(commands[cid]),'coverage_fraction':len(data)/len(commands[cid]),'metrics_are_lower_bounds':not complete,'unknown_reason':None if complete else(evidence_error or 'Observation audit time budget'),'same_target_settle_repetitions_represented_by_endpoint':80,**summary}
   if not complete:
    for key in ['max_new_points_any_moving_part','max_baseline_separation_worsening_m']:
     row['route_summary']['observed_partial_'+key]=summary.get(key);row['route_summary'][key]=None
   row['route_summary']['inspection_order']='entry, actual pre boundary, original goal, then breadth-first interval subdivision; command sequence unchanged'
   p=out/f'{cid}-route-evidence.json';_write(p,{'summary':row['route_summary'],'inspection_indices_in_actual_audit_order':[r['command_index']for r in reports[cid]],'reports':data,'unknown_groups_retained':True,'not_collision_or_holding_certificate':True});row['route_evidence_file']=str(p.resolve());row['route_evidence_file_sha256']=_sha(p)
 assert np.array_equal(before,ik.data.qpos)and all(np.array_equal(a,b)for a,b in zip(before_fk,ik._site_pose()))
 available=[r for r in rows if r['candidate_id']in commands];ranked=sorted(available,key=_ranking_key);ranking=[r['candidate_id']for r in ranked];display_ids=sorted(ranking[:3],key=lambda cid:hashlib.sha256((sourcehash+'|'+cid).encode()).hexdigest())
 for row in available:
  risk=row['route_summary'];row['brief_route']={'full_EEF_held_during_phase1':True,'maximum_native_phase1_position_drift_m':row['phase1_maximum_native_EEF_drift_m'],'maximum_native_phase1_orientation_drift_rad':row['phase1_maximum_native_EEF_rotation_rad'],'original_full_goal_unchanged':True,'new_preconfiguration_nodes':row['requested_node'],'phase1_commands':row['phase1_native_commands'],'predicted_phase2_commands':row['phase2_native_commands'],'phase1_settle_steps':row['phase1_settle_steps'],'predicted_phase2_settle_steps':80,'coverage_status':risk['status'],'checked_configurations':risk['checked_configurations'],'required_configurations':risk['required_configurations'],'max_new_ownership_unknown_points':risk.get('max_new_points_any_moving_part'),'max_persistent_ownership_unknown_worsening_m':risk.get('max_baseline_separation_worsening_m'),'partial_results_are_lower_bounds':risk['metrics_are_lower_bounds'],'phase2':'Prediction only; reconnect/recompile at actual phase1 boundary','scope':'All moving bodies/fingers/palm/wrist; all unknown groups retained. Soft ranking, no collision/identity/holding certification.'};row['brief_open']={'status':'not_audited','remaining_original_events':'Caller preserves original suffix; relative expressions bind at their actual entrances'}
  if risk['metrics_are_lower_bounds']:
   row['brief_route']['observed_new_points_lower_bound']=risk.get('observed_partial_max_new_points_any_moving_part')
   row['brief_route']['observed_persistent_worsening_lower_bound_m']=risk.get('observed_partial_max_baseline_separation_worsening_m')
   row['brief_route']['lower_bound_meaning']='Measured only at checked native indices; zero does not establish absence on unchecked indices.'
  row['selected_metadata']={k:deepcopy(row[k])for k in ['candidate_id','direction','requested_node','source_state_sha256','phase1_native_file','phase1_native_file_sha256','phase1_array_sha256','phase1_trajectory_sha256','phase1_nodes_sha256','phase1_qnodes','phase2_prediction_file','phase2_file_sha256','phase2_dispatchable','original_goal']};row['selected_metadata'].update(native_source_state_sha256=nativehash,expected_nodes_sha256=row['phase1_nodes_sha256'],expected_trajectory_sha256=row['phase1_trajectory_sha256'],phase2_actual_entry_recompile_required=True)
 for row in rows:_write(out/f'{row["candidate_id"]}-candidate.json',row)
 manifest={'schema':'sketchik.live-recovery-proposals.v1','source_state_sha256':sourcehash,'native_source_state_sha256':nativehash,'source_step':state['step'],'source_state_file':str((out/'source_state.json').resolve()),'original_goal':deepcopy(original_goal),'candidates':rows,'program_ranking':ranking,'program_choice':ranking[0]if ranking else None,'display_candidate_ids':display_ids,'shown_rows':[next(r for r in rows if r['candidate_id']==cid)for cid in display_ids],'order_rule':'ascending SHA256(source_state_sha256+"|"+original_candidate_id) within first up-to3 program-ranked available proposals','depth_sample_offset_px':depth_sample_offset_px,'held_reference_points':len(held),'held_identity_verified':False,'selection_policy_file_sha256':_sha(out/'selection-policy.json'),'input_provenance_file_sha256':_sha(out/'input-provenance.json'),'trace_file':str((out/'trace.json').resolve()),'trace_file_sha256':_sha(out/'trace.json'),'numerical_budget_s':numerical_budget_s,'numerical_wall_s':numerical_wall,'observation_audit_budget_s':audit_budget,'observation_audit_wall_s':time.perf_counter()-audit_started,'wall_s':time.perf_counter()-began,'complete_audit_ids':[r['candidate_id']for r in available if r['route_summary']['status']=='complete'],'state_restored_exact':True,'physical_steps':0,'model_calls':0,'phase2_dispatchable':False,'actual_phase1_boundary_must_recompile':True,'remaining_original_events_owned_by_caller':True,'unknown':'Observed ownership/held validity/unobserved space/actual tracking and task success remain unknown'}
 _write(out/'manifest.json',manifest);_write(out/'seal.json',{'manifest_canonical_sha256':record_digest(manifest),'file_sha256':{str(p.relative_to(out)):_sha(p)for p in sorted(out.rglob('*'))if p.is_file()and p.name!='seal.json'},'sealed_before_B':True})
 return manifest,rows
