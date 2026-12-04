"""Bounded robot-only self-motion continuation, without actions or model calls.

Trace both directions of the full-pose Jacobian nullspace at the REAL entry
pose. This retains continuous joint nodes, instead of returning the same EEF
pose to a solver that might discard the alternative arm configuration.
Observed geometry ranking and actual-entry compilation belong to the caller.
"""
import time
from copy import deepcopy
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from sketchik.motion_record import source_state,seal_motion,validate_motion,record_digest
from sketchik.kinematics import joint_trajectory


def jacobian(ik):
    jp=np.zeros((3,ik.model.nv));jr=np.zeros_like(jp)
    mujoco.mj_jacSite(ik.model,ik.data,jp,jr,ik.site_id)
    return np.vstack((jp[:,ik.dof_index],jr[:,ik.dof_index]))


def pose_error(ik,q,position,rotation):
    p,r=ik.fk(q)
    return np.r_[position-p,(Rotation.from_matrix(rotation)*Rotation.from_matrix(r).inv()).as_rotvec()]


def null_direction(matrix,previous=None,sign=1.):
    u,s,v=np.linalg.svd(matrix,full_matrices=True)
    if len(s)!=6 or s[-1]<=s[0]*1e-7:
        raise ValueError('Full six-dimensional task is singular or rank deficient')
    direction=v[-1].copy()
    if previous is None:direction*=sign
    elif np.dot(direction,previous)<0:direction*=-1
    return direction,s


def geometry_state(ik,ids):
    return ik.data.geom_xpos[ids].copy(),ik.data.geom_xmat[ids].reshape(-1,3,3).copy()


def shape_change(a,b,radius):
    centers_a,rot_a=a;centers_b,rot_b=b
    relative=rot_b@rot_a.transpose(0,2,1)
    cosine=np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1)
    skew=np.stack((relative[:,2,1]-relative[:,1,2],relative[:,0,2]-relative[:,2,0],relative[:,1,0]-relative[:,0,1]),axis=1)
    theta=np.arctan2(np.linalg.norm(skew,axis=1)/2,cosine)
    return float(np.max(np.linalg.norm(centers_b-centers_a,axis=1)+2*radius*np.sin(theta/2)))


def project_pose(ik,trial,position,rotation,deadline):
    q=np.asarray(trial,float).copy()
    for _ in range(12):
        if time.perf_counter()>=deadline:return None
        error=pose_error(ik,q,position,rotation)
        if np.linalg.norm(error[:3])<=1e-7 and np.linalg.norm(error[3:])<=1e-6:return q
        correction=np.linalg.lstsq(jacobian(ik),error,rcond=1e-9)[0]
        q+=correction
        if not np.isfinite(q).all()or np.any(q<ik.lower)or np.any(q>ik.upper):return None
    return None


def trace_self_motion(ik,source_q,*,spatial_step_m,max_nodes=24,budget_s=2.):
    """Return two finite continuation traces and their honest termination reason.

    spatial_step_m comes from the caller's observation sampling scale. It bounds
    each continuation step's predicted geometric change, NOT total arm motion,
    an endpoint offset permission or collision certification. No IK seed search.
    Finger joints and every FK cache are restored, including on errors.
    """
    q0=np.asarray(source_q,float)
    if q0.shape!=(7,)or not np.isfinite(q0).all()or np.any(q0<ik.lower)or np.any(q0>ik.upper):
        raise ValueError('Finite source arm joints within numerical limits required')
    if not np.isfinite(spatial_step_m)or spatial_step_m<=0 or not np.isfinite(budget_s)or budget_s<=0:
        raise ValueError('Positive finite spatial step and time budget required')
    if type(max_nodes)is not int or not 1<=max_nodes<=200:raise ValueError('Invalid numerical continuation budget')
    before=ik.data.qpos.copy();started=time.perf_counter();deadline=started+budget_s
    ids=np.flatnonzero(ik.model.geom_contype|ik.model.geom_conaffinity)
    if not len(ids):raise ValueError('Known collision shapes required for sampling scale')
    radius=ik.model.geom_rbound[ids]+1e-6
    if not np.isfinite(radius).all():raise ValueError('Finite shape sampling radii required')
    branches=[]
    try:
        position,rotation=ik.fk(q0);origin=geometry_state(ik,ids)
        # Each direction gets a bounded share; the total deadline remains binding.
        for sign in (-1.,1.):
            branch_deadline=min(deadline,time.perf_counter()+budget_s/2)
            q=q0.copy();previous=None;nodes=[];reason='node_budget'
            for _ in range(max_nodes):
                if time.perf_counter()>=branch_deadline:reason='time_budget';break
                ik.fk(q);current_shape=geometry_state(ik,ids)
                try:direction,singular_values=null_direction(jacobian(ik),previous,sign)
                except ValueError:reason='singular_task';break
                # FK derivative supplies a spatially meaningful continuation step.
                probe=q+1e-4*direction
                ik.fk(probe);speed=shape_change(current_shape,geometry_state(ik,ids),radius)/1e-4
                if speed<=1e-8:reason='no_resolvable_geometry_motion';break
                step=spatial_step_m/speed
                for j,value in enumerate(direction):
                    if value>0:step=min(step,.95*(ik.upper[j]-q[j])/value)
                    elif value<0:step=min(step,.95*(ik.lower[j]-q[j])/value)
                accepted=None
                for _ in range(10):
                    if step<=1e-8:break
                    projected=project_pose(ik,q+step*direction,position,rotation,branch_deadline)
                    if projected is not None:
                        ik.fk(projected);change=shape_change(current_shape,geometry_state(ik,ids),radius)
                        if change<=spatial_step_m*1.1:accepted=projected;break
                    step*=.5
                if accepted is None:reason='projection_or_joint_limit';break
                q=accepted;error=pose_error(ik,q,position,rotation)
                shape=geometry_state(ik,ids)
                nodes.append(dict(q=q.tolist(),position_error_m=float(np.linalg.norm(error[:3])),
                    rotation_error_rad=float(np.linalg.norm(error[3:])),
                    geometry_step_upper_bound_m=shape_change(current_shape,shape,radius),
                    geometry_from_source_upper_bound_m=shape_change(origin,shape,radius),
                    smallest_task_singular_value=float(singular_values[-1])))
                previous=direction
                if nodes[-1]['geometry_step_upper_bound_m']<spatial_step_m*.01:
                    reason='joint_limit_or_unresolvable_step';break
            branches.append(dict(direction=int(sign),nodes=nodes,termination=reason))
        return dict(source_q=q0.tolist(),reference_pose=dict(position=position.tolist(),quaternion_xyzw=Rotation.from_matrix(rotation).as_quat().tolist()),
            spatial_step_m=spatial_step_m,branches=branches,wall_s=time.perf_counter()-started,
            scope='Robot-only continuous fixed-full-EEF configuration search. Nodes are not dispatched, not collision checked and not actual holding evidence.',
            seed_searches=0,physical_steps=0,model_calls=0)
    finally:
        ik.data.qpos[:]=before
        ik.fk(before[ik.q_index])


def compile_self_motion(executor,nodes,*,expected_source,settle_steps=80,
                        expected_nodes_sha256=None,expected_trajectory_sha256=None):
    """Bind a retained joint continuation to its REAL physical entrance.

    This compiles only the constant-full-EEF preconfiguration. A later goal
    approach MUST be compiled at the actual new boundary, never concatenated
    from a predicted preconfiguration. No physical action is performed here.
    """
    began=time.perf_counter();state=executor.robot.state();entrance=source_state(state)
    if entrance!=source_state(expected_source):raise ValueError('Self-motion source changed')
    if type(settle_steps)is not int or not 0<=settle_steps<=200:raise ValueError('Invalid settling budget')
    qnodes=np.asarray([row['q']if isinstance(row,dict)else row for row in nodes],float)
    if qnodes.ndim!=2 or qnodes.shape[1]!=7 or not 1<=len(qnodes)<=200 or not np.isfinite(qnodes).all():
        raise ValueError('Retained finite continuation nodes required')
    nodes_hash=record_digest(qnodes.tolist())
    if expected_nodes_sha256 is not None and nodes_hash!=expected_nodes_sha256:
        raise ValueError('Continuation nodes differ from the selected frozen branch')
    ik=executor.ik;before=ik.data.qpos.copy();position=np.asarray(state['position']);rotation=Rotation.from_quat(state['quaternion_xyzw']).as_matrix()
    try:
        for name,value in zip(state['finger_joint_names'],state['finger_joint_positions']):
            ik.data.qpos[ik.model.joint(name).qposadr[0]]=value
        source_error=pose_error(ik,np.asarray(state['q']),position,rotation)
        if np.linalg.norm(source_error)>1e-7:raise ValueError('Actual source and robot-only FK disagree')
        commands=joint_trajectory(np.asarray(state['q']),qnodes)
        commands[-1]=qnodes[-1]
        if expected_trajectory_sha256 is not None and record_digest(commands.tolist())!=expected_trajectory_sha256:
            raise ValueError('Native commands differ from the reviewed continuation')
        if np.any(commands<ik.lower)or np.any(commands>ik.upper):raise ValueError('Joint limits exceeded')
        if len(commands)+settle_steps>executor.robot.max_steps-state['step']:raise ValueError('Physical budget insufficient')
        residuals=np.array([pose_error(ik,q,position,rotation)for q in commands])
        max_position=float(np.linalg.norm(residuals[:,:3],axis=1).max())
        max_rotation=float(np.linalg.norm(residuals[:,3:],axis=1).max())
        # Existing native IK numerical accuracy, not a new execution tolerance.
        if max_position>.0005 or max_rotation>np.deg2rad(.5):
            raise ValueError('Native interpolation does not retain the full EEF pose')
        planned=dict(event='motion_planned',source_step=state['step'],
            target_position=deepcopy(state['position']),target_quaternion_xyzw=deepcopy(state['quaternion_xyzw']),
            waypoints=[dict(position=deepcopy(state['position']),quaternion_xyzw=deepcopy(state['quaternion_xyzw']))],
            trajectory_steps=len(commands),joint_target_final=qnodes[-1].tolist(),
            gripper_command=state['gripper_command'],planning_wall_s=time.perf_counter()-began,
            planning_method='retained continuous full-EEF nullspace preconfiguration; no EEF-only re-solve',
            continuous_joint_nodes=qnodes.tolist(),
            continuation_nodes_sha256=nodes_hash,
            maximum_native_EEF_drift_m=max_position,maximum_native_EEF_rotation_rad=max_rotation,
            collision_checked=False,tracking_tolerances=dict(position_m=.005,orientation_deg=3.,max_joint_rad=.02))
        artifact=seal_motion(dict(version=1,executor_identity=id(executor),source_state=entrance,
            planned=planned,trajectory=commands.tolist(),settle_steps=settle_steps,position_tolerance_m=.005))
        validate_motion(artifact,state,id(executor))
        return artifact
    finally:
        ik.data.qpos[:]=before;ik.fk(before[ik.q_index])


def actual_hold_guard(reference):
    """Enforce the stated pose hold during physics, not holding/task success."""
    p=np.asarray(reference['position']);r=Rotation.from_quat(reference['quaternion_xyzw'])
    def check(state):
        pe=float(np.linalg.norm(np.asarray(state['position'])-p))
        re=float((Rotation.from_quat(state['quaternion_xyzw'])*r.inv()).magnitude())
        if state['gripper_command']!=reference['gripper_command']or pe>.005 or re>np.deg2rad(3.):
            return dict(reason='Actual nullspace preconfiguration did not maintain the authorized pose hold',
                position_error_m=pe,rotation_error_rad=re,gripper_command=state['gripper_command'])
        return None
    return check


def phase_complete(result,artifact,actual_state,*,episode_ended=False):
    """Numeric convergence alone must not consume an interrupted prephase."""
    if result.get('converged')is not True:return False
    if result.get('stop_evidence')is not None:return False
    if episode_ended or actual_state.get('done')or result.get('episode_ended'):return False
    if source_state(result.get('state',{}))!=source_state(actual_state):return False
    count=actual_state['step']-artifact['source_state']['step']
    if result.get('actions')!=count or count<len(artifact['trajectory']):return False
    if result.get('tracking',{}).get('final_goal_commanded')is not True:return False
    if actual_hold_guard(artifact['source_state'])(actual_state)is not None:return False
    return bool(np.max(np.abs(np.asarray(actual_state['q'])-artifact['planned']['joint_target_final']))<=.02)
