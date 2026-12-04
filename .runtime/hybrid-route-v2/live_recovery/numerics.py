"""Shared live numeric methods; immutable old experiment copies are never imported.

Functions were extracted unchanged from the prior finite experiment helpers.
Their only solver dependency is the current generic nullspace module below.
No simulator, model call, global import path change or task adapter is loaded.
"""
from pathlib import Path
from copy import deepcopy
import importlib.util
import time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from sketchik.kinematics import joint_trajectory
from sketchik.motion_record import source_state,seal_motion,validate_motion,record_digest

spec=importlib.util.spec_from_file_location('_live_recovery_shared_nullspace',Path(__file__).resolve().parent.parent/'nullspace_repair.py')
ns=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ns)

def connect(ik,start_q,goal,deadline,cell=.004):
 q=np.array(start_q,float);position,rotation=ik.fk(q);target=np.array(goal['position']);r0=Rotation.from_matrix(rotation);r1=Rotation.from_quat(goal['quaternion_xyzw']);slerp=Slerp([0,1],Rotation.from_quat([r0.as_quat(),r1.as_quat()]));delta=target-position;count=max(1,int(np.ceil(np.linalg.norm(delta)/cell)),int(np.ceil((r1*r0.inv()).magnitude()*np.max(ik.model.geom_rbound)/cell)));alpha=0.;step=1/count;nodes=[];ids=np.flatnonzero(ik.model.geom_contype|ik.model.geom_conaffinity);radius=ik.model.geom_rbound[ids]+1e-6
 while alpha<1-1e-12:
  if time.perf_counter()>=deadline:return {'status':'unknown_time_budget','nodes':nodes,'last_fraction':alpha}
  ik.fk(q);before=ns.geometry_state(ik,ids);accepted=None;try_step=min(step,1-alpha)
  for _ in range(12):
   a=min(1,alpha+try_step);p=position+a*delta;r=slerp(a).as_matrix();trial=ns.project_pose(ik,q,p,r,deadline)
   if trial is not None:
    ik.fk(trial);change=ns.shape_change(before,ns.geometry_state(ik,ids),radius)
    if change<=cell*1.1:accepted=trial;break
   try_step*=.5
  if accepted is None:return {'status':'projection_or_joint_limit_or_budget_unknown','nodes':nodes,'last_fraction':alpha}
  q=accepted;alpha=a;err=ns.pose_error(ik,q,p,r);nodes.append({'q':q.tolist(),'fraction':alpha,'position_error_to_intermediate_m':float(np.linalg.norm(err[:3])),'rotation_error_to_intermediate_rad':float(np.linalg.norm(err[3:])),'geometry_step_upper_bound_m':change});step=min(step,try_step*2)
 p,r=ik.fk(q);return {'status':'connected','nodes':nodes,'endpoint_position_error_m':float(np.linalg.norm(p-target)),'endpoint_rotation_error_rad':float((Rotation.from_matrix(r)*r1.inv()).magnitude()),'method':'deterministic least-norm local projection; no RobotIK.solve or restart seeds'}

def compile_actual_approach(executor,actual_pre,original_goal,*,budget_s=.6,cell_m=.004,settle_steps=80):
    if source_state(executor.robot.state())!=source_state(actual_pre):raise ValueError('Actual pre source changed before approach compile')
    if not np.isfinite(budget_s)or budget_s<=0 or not np.isfinite(cell_m)or cell_m<=0:raise ValueError('Finite explicit approach projection budget/grid required')
    if type(settle_steps)is not int or not 0<=settle_steps<=200:raise ValueError('Invalid native settle budget')
    ik=executor.ik
    for name,value in zip(actual_pre['finger_joint_names'],actual_pre['finger_joint_positions']):ik.data.qpos[ik.model.joint(name).qposadr[0]]=value
    p0,r0=ik.fk(actual_pre['q']);pre_qpos=ik.data.qpos.copy();began=time.perf_counter()
    if np.linalg.norm(p0-actual_pre['position'])>1e-8 or (Rotation.from_matrix(r0)*Rotation.from_quat(actual_pre['quaternion_xyzw']).inv()).magnitude()>1e-8:raise ValueError('Actual pre and current robot-only FK differ')
    try:
        connection=connect(ik,np.asarray(actual_pre['q']),deepcopy(original_goal),time.perf_counter()+budget_s,cell=cell_m)
        if connection['status']!='connected':return dict(status='not_compiled',reason=connection['status'],connection=connection,physical_steps=0)
        nodes=[row['q']for row in connection['nodes']]
        if not nodes:raise ValueError('No actual-pre approach nodes')
        commands=joint_trajectory(np.asarray(actual_pre['q']),nodes);commands[-1]=nodes[-1]
        if not np.isfinite(commands).all()or np.any(commands<ik.lower)or np.any(commands>ik.upper):raise ValueError('Native approach arrays invalid/outside actual limits')
        if len(commands)+settle_steps>executor.robot.max_steps-actual_pre['step']:raise ValueError('Insufficient actual remaining physical budget')
        positions=[];quaternions=[]
        for q in commands:
            p,r=ik.fk(q);positions.append(p.tolist());quaternions.append(Rotation.from_matrix(r).as_quat().tolist())
        positions=np.asarray(positions);rotations=Rotation.from_quat(quaternions);target=np.asarray(original_goal['position']);target_rotation=Rotation.from_quat(original_goal['quaternion_xyzw']);pe=float(np.linalg.norm(positions[-1]-target));re=float((rotations[-1]*target_rotation.inv()).magnitude())
        if pe>.0005 or re>np.deg2rad(.5):raise ValueError('Native endpoint does not reach original full goal numerically')
        delta=target-p0
        if np.dot(delta,delta)>1e-20:
            fraction=(positions-p0)@delta/(delta@delta);nearest=p0+fraction[:,None]*delta;orthogonal=np.linalg.norm(positions-nearest,axis=1)
        else:fraction=np.linspace(0,1,len(commands));orthogonal=np.linalg.norm(positions-p0,axis=1)
        reference=Slerp([0,1],Rotation.from_quat([Rotation.from_matrix(r0).as_quat(),target_rotation.as_quat()]))(np.clip(fraction,0,1))
        audit=dict(native_configurations=len(commands),all_native_q=commands.tolist(),all_native_EEF_positions_m=positions.tolist(),all_native_EEF_quaternions_xyzw=quaternions,all_finite_and_actual_joint_limits=True,endpoint_position_error_m=pe,endpoint_rotation_error_rad=re,maximum_orthogonal_position_deviation_from_reference_segment_m=float(orthogonal.max()),reference_progress_range=[float(fraction.min()),float(fraction.max())],maximum_orientation_deviation_from_position_parametrized_Slerp_rad=float((rotations*reference.inv()).magnitude().max()),scope='Exact native FK curves from joint interpolation, not declared exact Cartesian commands; no collision/support/task-success certification')
        planned=dict(event='motion_planned',source_step=actual_pre['step'],target_position=deepcopy(original_goal['position']),target_quaternion_xyzw=deepcopy(original_goal['quaternion_xyzw']),waypoints=[deepcopy(original_goal)],trajectory_steps=len(commands),joint_target_final=deepcopy(nodes[-1]),gripper_command=actual_pre['gripper_command'],planning_wall_s=time.perf_counter()-began,ik_wall_s=0.,ik_solves=0,planning_method='Actual-pre nearest continuous least-norm projection and XYZ/Slerp nodes; native quintic JOINT interpolation; no restart/seed IK',continuous_joint_nodes=deepcopy(nodes),continuation_nodes_sha256=record_digest(nodes),collision_checked=False,tracking_tolerances=executor._tracking_tolerances(.005))
        artifact=seal_motion(dict(version=1,executor_identity=id(executor),source_state=source_state(actual_pre),planned=planned,trajectory=commands.tolist(),settle_steps=settle_steps,position_tolerance_m=.005))
        if source_state(executor.robot.state())!=source_state(actual_pre):raise ValueError('Actual pre changed during numerical projection')
        validate_motion(artifact,executor.robot.state(),id(executor))
        return dict(status='compiled_from_actual_pre',artifact=artifact,connection=connection,native_FK_audit=audit,actual_source=source_state(actual_pre),IK_seed_solves=0,physical_steps_added_by_compilation=0)
    finally:
        ik.data.qpos[:]=pre_qpos;ik.fk(actual_pre['q'])

def approach_complete(result,artifact,state,episode_ended=False):
    """An interrupted/partial goal approach cannot authorize the original OPEN."""
    from sketchik.motion_record import source_state
    import numpy as np
    from scipy.spatial.transform import Rotation
    if result.get('converged')is not True or result.get('stop_evidence')is not None:return False
    if episode_ended or state.get('done')or result.get('episode_ended'):return False
    if source_state(result.get('state',{}))!=source_state(state):return False
    count=state['step']-artifact['source_state']['step']
    if result.get('actions')!=count or count<len(artifact['trajectory']):return False
    if result.get('tracking',{}).get('final_goal_commanded')is not True:return False
    p=artifact['planned']
    if state['gripper_command']!=p['gripper_command']:return False
    return bool(np.linalg.norm(np.asarray(state['position'])-p['target_position'])<=artifact['position_tolerance_m']
        and (Rotation.from_quat(state['quaternion_xyzw'])*Rotation.from_quat(p['target_quaternion_xyzw']).inv()).magnitude()<=np.deg2rad(3.)
        and np.max(np.abs(np.asarray(state['q'])-p['joint_target_final']))<=.02)
