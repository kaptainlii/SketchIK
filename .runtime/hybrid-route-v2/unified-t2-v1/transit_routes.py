"""Source-bound, same-goal transit alternatives for the explicit T2 experiment.

No release, contact or task certification. Observed geometry only ranks finite
routes. B must judge whether leaving the original segment preserves its intent.
"""
from copy import deepcopy
from pathlib import Path
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation
from conservative_evidence import ConservativeEvidence
from cpu_math import blas_scope
from t2_choice_candidates import restore, configuration
from t2_choice_candidates_v2 import summarize
from sketchik.motion_record import source_state, record_digest, validate_motion,seal_motion
from sketchik.robot_geometry import gripper_geometry_in_eef


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def route_waypoints(state, goal, offset):
    """Two displaced transit points, then the exact original full target."""
    offset=np.asarray(offset, float)
    if offset.shape!=(3,) or not np.isfinite(offset).all():
        raise ValueError('Finite world offset required')
    return [dict(position=(np.asarray(state['position'])+offset).tolist(),
                 quaternion_xyzw=deepcopy(state['quaternion_xyzw'])),
            dict(position=(np.asarray(goal['position'])+offset).tolist(),
                 quaternion_xyzw=deepcopy(goal['quaternion_xyzw'])), deepcopy(goal)]


def sample_indices(artifact):
    count=len(artifact['trajectory'])
    # These are sparse native-array samples, including entry/goal. This is
    # never a continuous-path collision certificate or complete bend audit.
    return sorted(set(np.linspace(0,count-1,min(13,count),dtype=int).tolist()
        +artifact['planned'].get('native_phase_end_indices',[])))


def compile_recontact(executor,waypoints,*,budget_s=1.2):
    """Joint-space exit/reorientation, then a local Cartesian contact approach.

    Each full pose is freshly solved. No waypoint/event or physical result is
    silently substituted. The intermediate joint curve is NOT an EEF line or
    SLERP, and must be shown/audited as the exact compiled array.
    """
    from sketchik.kinematics import joint_trajectory,IKError
    from numerics import connect
    if len(waypoints)!=3:raise ValueError('Recontact requires exit, precontact and contact full poses')
    state=executor.robot.state();ik=executor.ik;began=time.perf_counter();deadline=began+budget_s
    commands=[];ends=[];targets=[];q=np.asarray(state['q']);original=ik.data.qpos.copy();solves=0
    try:
        with blas_scope():
            configuration(ik,state)
            for point in waypoints[:2]:
                with ik.limit_search(timeout_s=max(.001,deadline-time.perf_counter())):
                    solution=ik.solve(point['position'],point['quaternion_xyzw'],q)
                segment=joint_trajectory(q,[solution.q]);commands.append(segment)
                ends.append(sum(map(len,commands))-1);q=solution.q;targets.append(q.tolist());solves+=1
            connection=connect(ik,q,waypoints[-1],deadline,cell=.004)
            if connection['status']!='connected':raise IKError('Final normal approach not connected: '+connection['status'])
            nodes=[row['q']for row in connection['nodes']]
            if not nodes:raise IKError('No final contact approach nodes')
            commands.append(joint_trajectory(q,nodes));ends.append(sum(map(len,commands))-1)
            trajectory=np.concatenate(commands);trajectory[-1]=nodes[-1];targets.append(nodes[-1])
            if not np.isfinite(trajectory).all()or np.any(trajectory<ik.lower)or np.any(trajectory>ik.upper):
                raise ValueError('Native recontact commands outside actual joint limits')
            if len(trajectory)+80>executor.robot.max_steps-state['step']:
                raise RuntimeError('Insufficient episode budget for recontact')
            goal=waypoints[-1];position,rotation=ik.fk(nodes[-1])
            pe=float(np.linalg.norm(position-goal['position']))
            re=float((Rotation.from_matrix(rotation)*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude())
            if pe>.0005 or re>np.deg2rad(.5):raise IKError('Full contact endpoint FK does not match')
            planned=dict(event='motion_planned',source_step=state['step'],target_position=deepcopy(goal['position']),
                target_quaternion_xyzw=deepcopy(goal['quaternion_xyzw']),waypoints=deepcopy(waypoints),
                trajectory_steps=len(trajectory),planning_wall_s=time.perf_counter()-began,
                ik_solves=solves,joint_target_final=targets[-1],gripper_command=state['gripper_command'],
                tracking_tolerances=executor._tracking_tolerances(.005),collision_checked=False,
                native_phase_end_indices=ends,waypoint_joint_targets=targets,
                planning_method='native joint interpolation for exit/reorientation; local full-pose Cartesian final contact approach',
                intermediate_EEF_line_or_Slerp_preserved=False,
                ik_endpoint_position_error_m=pe,ik_endpoint_rotation_error_rad=re)
            artifact=seal_motion(dict(version=1,executor_identity=id(executor),source_state=source_state(state),
                planned=planned,trajectory=trajectory.tolist(),settle_steps=80,position_tolerance_m=.005))
            validate_motion(artifact,state,id(executor));return artifact
    finally:
        ik.data.qpos[:]=original;ik.fk(state['q'])


def audit_compiled_routes(executor,state,fixture,held,rows,folder,*,audit_s=3.):
    """Soft, sparse whole-arm evidence for sealed arrays; never a collision gate."""
    if not np.isfinite(audit_s)or audit_s<=0:raise ValueError('Positive finite soft audit budget required')
    ik=executor.ik;folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with restore(ik),blas_scope():
        evidence=None;error=None;setup=time.perf_counter()
        if rows:
            try:evidence=ConservativeEvidence(ik,state,Path(fixture),np.asarray(held).reshape(-1,3))
            except (ValueError,RuntimeError,OSError) as exc:error=str(exc)
        # Setup is recorded separately. It cannot silently use up the complete
        # inspection budget and leave every advertised route with zero samples.
        setup_wall=time.perf_counter()-setup;deadline=time.perf_counter()+audit_s
        data={r['candidate_id']:[] for r in rows};natives={}
        for row in rows:
            native=json.loads(Path(row['compiled_motion_file']).read_text())
            natives[row['candidate_id']]=native
            indices=sample_indices(native)
            # Goal first: a detour cannot cure an impossible endpoint. Then
            # sample the rest of the commanded path without claiming coverage.
            row['audit_order']=[indices[-1],*indices[:-1]]
        while evidence is not None and time.perf_counter()<deadline:
            progressed=False
            for row in rows:
                cid=row['candidate_id'];i=len(data[cid])
                if i>=len(row['audit_order']) or time.perf_counter()>=deadline:continue
                index=row['audit_order'][i]
                data[cid].append(dict(command_index=index,**evidence.compare(natives[cid]['trajectory'][index])))
                progressed=True
            if not progressed:break
        for row in rows:
            reports=data[row['candidate_id']]
            row['brief_route']=dict(status='sampled_observation_only',
                requested_samples=len(row['audit_order']),
                total_native_configurations=len(natives[row['candidate_id']]['trajectory']),
                metrics_are_lower_bounds=True,
                gripper_unchanged=True,
                source_self_or_contact_points_retained_separately=True,
                unknown_reason=error,**summarize(reports))
            if reports:
                worst=max(reports,key=lambda r:r['soft_vector']['max_new_points_any_moving_part'])
                row['pre_q']=deepcopy(natives[row['candidate_id']]['trajectory'][worst['command_index']])
                row['preview_native_command_index']=worst['command_index']
                row['witnesses']=[dict(part=part,**w)for part,groups in worst['parts'].items()
                    for w in groups['current_observed_ownership_unknown']['new_witnesses']]
            row['brief_open']=dict(status='not_changed',original_events_owned_by_parent=True)
            write(folder/f"{row['candidate_id']}-evidence.json",dict(reports=reports,summary=row['brief_route']))
        # Compare only equally sampled rows. Sparse zeroes are not safe scores;
        # they are merely observed witnesses for B, including the actual goal.
        def rank(row):
            risk=row['brief_route'];n=risk['checked_configurations']
            return (-n, risk['max_new_points_any_moving_part'] if n else float('inf'),
                    risk['max_baseline_separation_worsening_m'] if n else float('inf'),row['candidate_id'])
        ranked=sorted(rows,key=rank)
    return ranked,dict(evidence_setup_wall_s=setup_wall)


def generate(executor, state, goal, fixture, held, folder, *, budget_s=5., audit_s=3.):
    folder=Path(folder);folder.mkdir(exist_ok=False)
    if source_state(executor.robot.state())!=source_state(state):
        raise ValueError('Transit proposal source changed')
    began=time.perf_counter();ik=executor.ik;rows=[];attempts=[]
    before=ik.data.qpos.copy()
    with restore(ik), blas_scope():
        origin,rotation=configuration(ik,state)
        hand=gripper_geometry_in_eef(ik,origin,rotation,state)
        bounds=np.asarray(hand['palm_and_fixed_hand']['bounds_in_eef_tool_m'])
        span=float(np.max(bounds[1]-bounds[0]))
        if not np.isfinite(span) or span<=0:raise ValueError('Known hand extent required')
        # All directions and scales derive from world axes and the actual hand,
        # not a named task, cached successful route or privileged scene shape.
        directions=[[0,0,1],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]]
        deadline=time.perf_counter()+budget_s
        for scale in (.5,1.):
            for direction in directions:
                if time.perf_counter()>=deadline:break
                cid=f'D{len(attempts):02d}'
                offset=np.asarray(direction)*span*scale
                points=route_waypoints(state,goal,offset)
                configuration(ik,state)
                try:
                    with ik.limit_search(timeout_s=min(.7,max(.001,deadline-time.perf_counter()))):
                        artifact=executor.prepare_motion(points)
                    validate_motion(artifact,state,id(executor))
                except (ValueError,RuntimeError) as exc:
                    if type(exc).__name__ not in ('IKError','ValueError','RuntimeError'):raise
                    if type(exc) is RuntimeError and not str(exc).startswith('Insufficient episode budget'):raise
                    attempts.append(dict(candidate_id=cid,status='unavailable',error=str(exc)))
                    continue
                path=folder/f'{cid}-native.json';write(path,artifact)
                # The full waypoint plan is compiled/sealed at this real source;
                # no future-relative expression or gripper event is introduced.
                row=dict(candidate_id=cid,kind='same_full_goal_transit_detour',waypoints=points,
                    world_offset_m=offset.tolist(),original_goal=deepcopy(goal),
                    compiled_motion_file=str(path.resolve()),artifact_id=artifact['artifact_id'],
                    pre_q=deepcopy(artifact['trajectory'][len(artifact['trajectory'])//2]),
                    source_state_sha256=record_digest(source_state(state)))
                rows.append(row);attempts.append(dict(candidate_id=cid,status='compiled'))
        numerical_wall=time.perf_counter()-began
        ranked,audit=audit_compiled_routes(executor,state,fixture,held,rows,folder,audit_s=audit_s)
        setup_wall=audit['evidence_setup_wall_s']
    if not np.array_equal(before,ik.data.qpos):raise RuntimeError('Transit generation changed IK source')
    manifest=dict(source_state_sha256=record_digest(source_state(state)),original_goal=deepcopy(goal),
        candidates=rows,shown_rows=ranked[:2],attempts=attempts,numerical_wall_s=numerical_wall,
        evidence_setup_wall_s=setup_wall,total_wall_s=time.perf_counter()-began,
        physical_steps=0,model_calls=0,not_collision_or_task_certificate=True)
    write(folder/'manifest.json',manifest)
    return manifest,rows


def prepare(executor, state, row):
    """Admit exactly the selected source-bound arrays; never reinterpret JSON."""
    if row['source_state_sha256']!=record_digest(source_state(state)):
        raise ValueError('Selected transit route source changed')
    native=json.loads(Path(row['compiled_motion_file']).read_text())
    validate_motion(native,state,id(executor))
    if native['artifact_id']!=row['artifact_id']:
        raise ValueError('Selected transit artifact changed')
    goal=row['original_goal'];planned=native['planned']
    if (np.linalg.norm(np.asarray(planned['target_position'])-goal['position'])>1e-10
            or (Rotation.from_quat(planned['target_quaternion_xyzw'])*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude()>1e-10
            or planned['gripper_command']!=state['gripper_command']):
        raise ValueError('Transit goal or gripper was changed')
    from numerics import approach_complete
    return dict(compiled=dict(parameters=deepcopy(goal),compiled_motion=native,
        parameter_source='selected_same_full_goal_detour'),
        complete=lambda result,artifact,actual:approach_complete(result,artifact,actual))
