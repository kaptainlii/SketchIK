"""One measured straight-push goal across a bounded recontact, explicit T2 only.

The model selects a numerically compiled contact posture. The original measured
patch pair, direction, offset goal, gripper command and travel ceiling cannot
change. Hinged or unmeasured motion is never treated as straight translation.
"""
from copy import deepcopy
from pathlib import Path
import json,time
import numpy as np
from scipy.spatial.transform import Rotation
from sketchik.linear_push import LinearPush, ALIGNMENT_PATCH_KEYS, OFFSET_TOLERANCE_M
from sketchik.motion_record import source_state, record_digest
from coordinator import snapshot
from itertools import product


def finger_surface_samples(ik,origin,rotation,state):
    """Actual known robot collision surfaces, never task-object model geometry."""
    model,data=ik.model,ik.data;rows=[]
    roots=[int(model.jnt_bodyid[model.joint(name).id])for name in state['finger_joint_names']]
    for geom in range(model.ngeom):
        if not(model.geom_contype[geom]or model.geom_conaffinity[geom]):continue
        body=int(model.geom_bodyid[geom])
        while body and body not in roots:body=int(model.body_parentid[body])
        if not body:continue
        kind=int(model.geom_type[geom])
        if kind==6:
            # All boundary grid samples lie on the actual collision box.
            unit=np.array([p for p in product((-1.,0.,1.),repeat=3)if max(abs(v)for v in p)==1.])
            vertices=unit*np.asarray(model.geom_size[geom])
        elif kind==7:
            mesh=int(model.geom_dataid[geom]);first=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
            vertices=np.asarray(model.mesh_vert[first:first+count])
            if len(vertices)>128:vertices=vertices[np.linspace(0,len(vertices)-1,128,dtype=int)]
        else:continue
        world=vertices@np.asarray(data.geom_xmat[geom]).reshape(3,3).T+np.asarray(data.geom_xpos[geom])
        local=(world-np.asarray(origin))@np.asarray(rotation)
        for point in local:rows.append({'point':point.tolist(),'finger_index':roots.index(body),
            'geometry_name':model.geom(geom).name,'kind':'known_finger_collision_surface'})
    return rows


def contact_candidates(state, geometry, relation, reference, observed_points=None, contact_samples=()):
    """Preserve an actually observed contact footprint while changing hand tilt."""
    if geometry.get('source_step')!=state['step']:
        return []
    pads=np.asarray(geometry.get('pad_centres_in_eef_tool_m',[]),float)
    if pads.shape!=(2,3)or not np.isfinite(pads).all():return []
    normal=np.asarray(relation['outward_normal_world'],float)
    normal=normal/np.linalg.norm(normal)
    rotation=Rotation.from_quat(state['quaternion_xyzw']);origin=np.asarray(state['position'])
    controls=[{'point':point.tolist(),'kind':'pad_center','pad_index':i}for i,point in enumerate(pads)]
    controls.extend(deepcopy(list(contact_samples)))
    local=np.asarray([c['point']for c in controls])
    worlds=rotation.apply(local)+origin
    from scipy.spatial import cKDTree
    if observed_points is None or len(observed_points)<3:return []
    points=np.asarray(observed_points,float)
    distances,nearest=cKDTree(points).query(worlds)
    selected=int(np.argmin(distances))
    if distances[selected]>.020:return []
    contact=points[nearest[selected]]+.001*normal
    xy=contact@np.asarray(reference['basis'])[:,:2]
    if cKDTree(reference['outer_xy']).query(xy)[0]>.020:return []
    rows=[]
    for degrees in (15.,-15.,30.,-30.):
        for axis in (0,1):
            vector=np.zeros(3);vector[axis]=np.deg2rad(degrees)
            changed=rotation*Rotation.from_rotvec(vector)
            endpoint=contact-changed.apply(local[selected])
            retreat=origin+.025*normal
            pre=endpoint+.025*normal
            rows.append({'candidate_id':f'P{len(rows)}','contact_pad_index':controls[selected].get('pad_index'),
                'contact_reference':deepcopy(controls[selected]),
                'local_tilt_axis':'XYZ'[axis],'tilt_deg':degrees,
                'contact_world_m':contact.tolist(),
                'waypoints':[
                    {'position':retreat.tolist(),'quaternion_xyzw':rotation.as_quat().tolist()},
                    {'position':pre.tolist(),'quaternion_xyzw':changed.as_quat().tolist()},
                    {'position':endpoint.tolist(),'quaternion_xyzw':changed.as_quat().tolist()}]})
    return rows


def panel_contact_points(relation, reference, points):
    """Current-depth support inside the SAME original measured panel footprint.

    No bounding-box fill and no assumed handle depth. A historical patch alone
    cannot create a current contact point, even if its plane is still tracked.
    """
    from scipy.spatial import cKDTree
    points=np.asarray(points,float).reshape(-1,3)
    if not len(points):return points
    normal=np.asarray(relation['outward_normal_world'],float)
    centre=relation.get('initial_outer_patch_world_m')
    initial=relation.get('initial_signed_offset_m')
    if centre is None or initial is None:return np.empty((0,3))
    plane=np.asarray(centre)@normal+relation['signed_offset_m']-initial
    local=points@np.asarray(reference['basis'])[:,:2]
    support=cKDTree(reference['outer_xy']).query(local)[0]
    keep=(np.abs(points@normal-plane)<=.004)&(support<=.012)
    return points[keep]


def hand_envelope_points(geometry,contact_samples):
    from itertools import product
    hull=[]
    if contact_samples:hull.append(np.asarray([row['point']for row in contact_samples]))
    if geometry:
        for part in [*geometry.get('fingers',[]),geometry.get('palm_and_fixed_hand',{}),
                geometry.get('rigid_wrist_link',{})]:
            bounds=np.asarray(part.get('bounds_in_eef_tool_m',[]))
            if bounds.shape==(2,3):hull.append(np.asarray(list(product(*zip(*bounds)))))
    if not hull:raise ValueError('Known hand geometry required')
    return np.concatenate(hull)


def recontact_relation_supported(before,after,maximum_observed_hand_advance,remaining):
    """Allow actual panel progress, not identity changes or unexplained jumps."""
    if after is None or any(before.get(k)is None or before.get(k)!=after.get(k)for k in ALIGNMENT_PATCH_KEYS):
        return False
    progress=before['signed_offset_m']-after['signed_offset_m']
    return bool(-OFFSET_TOLERANCE_M<=progress<=min(maximum_observed_hand_advance,remaining)+OFFSET_TOLERANCE_M)


def panel_postures(state, relation, reference, points, contact_samples, *, geometry=None):
    """Recontact a visible part of the same panel with fingers into its normal.

    Contact location may change; the tracked object/effect goal never changes.
    This is offered only by the explicit push-effect handler without authored
    hard constraints. B sees all proposed points and must approve the meaning.
    """
    if not contact_samples:return []
    supported=panel_contact_points(relation,reference,points)
    if len(supported)<3:return []
    normal=np.asarray(relation['outward_normal_world'],float)
    normal/=np.linalg.norm(normal)
    local=np.asarray([row['point']for row in contact_samples])
    tip=int(np.argmax(local[:,2]));control=local[tip]
    from sketchik.kinematics import rotation_from_directions
    current=Rotation.from_quat(state['quaternion_xyzw']);origin=np.asarray(state['position'])
    actual_tip=current.apply(control)+origin
    nearest=int(np.argmin(np.linalg.norm(supported-actual_tip,axis=1)))
    centre=supported.mean(axis=0)
    middle=int(np.argmin(np.linalg.norm(supported-centre,axis=1)))
    locations=list(dict.fromkeys([nearest,middle]))
    envelope=hand_envelope_points(geometry,contact_samples)
    rows=[]
    for point in locations:
        contact=supported[point]+.001*normal
        # Normal fixes fingertip approach; perpendicular closing directions
        # leave alternative wrist/elbow configurations for the same effect.
        tangents=[np.eye(3)[i] for i in np.argsort(np.abs(normal))[:2]]
        for tangent in tangents:
            for sign in (1.,-1.):
                changed=Rotation.from_quat(rotation_from_directions(-normal,sign*tangent))
                endpoint=contact-changed.apply(control)
                # Retreat far enough for the known hand AND wrist to rotate
                # outside this observed plane. Other obstacles remain unknown.
                current_min=float(np.min((current.apply(envelope)+origin-contact)@normal))
                target_min=float(np.min((changed.apply(envelope)+endpoint-contact)@normal))
                retreat=origin+max(.025,.020-current_min)*normal
                pre=endpoint+max(.025,.020-target_min)*normal
                rows.append(dict(candidate_id=f'F{len(rows)}',kind='same_measured_panel_recontact',
                    contact_reference=deepcopy(contact_samples[tip]),contact_world_m=contact.tolist(),
                    current_depth_supported=True,original_panel_footprint_preserved=True,
                    waypoints=[dict(position=retreat.tolist(),quaternion_xyzw=current.as_quat().tolist()),
                        dict(position=pre.tolist(),quaternion_xyzw=changed.as_quat().tolist()),
                        dict(position=endpoint.tolist(),quaternion_xyzw=changed.as_quat().tolist())]))
    return rows


def recontact_approach_evidence(row,output,state,normal,remaining):
    """An unfinished INTERNAL approach may precede the same measured push.

    This does not accept a failed authored move, assert contact, or certify the
    object goal. A small outward gap on the selected contact corridor is travel
    the original push can still cover. Actual object progress remains required.
    """
    if (output.get('converged')is not False or output.get('stop_evidence')
            or output.get('episode_ended')or state.get('done')
            or output.get('tracking',{}).get('final_goal_commanded')is not True):return None
    reference=row.get('contact_reference',{}).get('point');contact=row.get('contact_world_m')
    if reference is None or contact is None:return None
    orientation=Rotation.from_quat(state['quaternion_xyzw'])
    intended=Rotation.from_quat(row['waypoints'][-1]['quaternion_xyzw'])
    if (orientation*intended.inv()).magnitude()>np.deg2rad(3.):return None
    actual=orientation.apply(reference)+np.asarray(state['position'])
    normal=np.asarray(normal,float);normal/=np.linalg.norm(normal)
    delta=actual-np.asarray(contact);gap=float(delta@normal)
    lateral=float(np.linalg.norm(delta-gap*normal))
    # The original panel footprint sampler uses a 12mm local support corridor.
    # No unspent axial authorization is invented to bridge an outward gap.
    if not -.004<=gap<remaining or lateral>.012:return None
    return dict(kind='internal_recontact_approach_only',original_numeric_converged=False,
        actual_finger_surface_world_m=actual.tolist(),selected_observed_contact_world_m=contact,
        outward_approach_gap_m=gap,lateral_corridor_error_m=lateral,
        remaining_original_axial_travel_m=remaining,contact_certified=False,
        original_measured_object_goal_still_required=True)


def diverse_routes(ranked):
    """Offer one best member per numeric strategy family before duplicates."""
    result=[];seen=set()
    for row in ranked:
        family=row['candidate_id'][0]
        if family not in seen:result.append(row);seen.add(family)
        if len(result)==3:return result
    for row in ranked:
        if row not in result:result.append(row)
        if len(result)==3:break
    return result


def run(controller,**context):
    """One T2 stage; a real failed continuation can get ONE fresh posture choice.

    Never double-query the unchanged source. A different physical stop is new
    evidence; do not cancel A's next sketch before this bounded T2 is exhausted.
    """
    hub=context['hub'];monitor=context['push_monitor'];entry=hub.robot.steps
    first=_attempt(controller,**context)
    if (not first.pop('_retry_posture',False)or hub.robot.steps==entry
            or hub.robot.done or monitor is None):
        return {k:v for k,v in first.items()if not k.startswith('_')}
    used=max(0.,float((np.asarray(hub.robot.state()['position'])-monitor.origin)@monitor.axis),
        first.pop('_minimum_used_axial',0.))
    follow=deepcopy({k:v for k,v in context.items()if k not in ('hub','grounder','run_phase','push_monitor')})
    follow.update(hub=hub,grounder=context['grounder'],run_phase=context['run_phase'],push_monitor=monitor,
        folder=Path(context['folder'])/'followup_posture',description=hub.observe()[0],
        compiled=first['_last_compiled'],output=first['_last_output'],
        failure={'failure_stage':'linear_push','executed':True,'error':first['reason'],
            'previous_actual_T2_strategy':first.get('_selected_strategy','S0'),'actual_motion':first['_last_output']},
        minimum_used_axial=used,skip_straight=True,
        excluded_candidate_ids=[first.get('_selected_strategy','S0')])
    answer=_attempt(controller,**follow)
    return {k:v for k,v in answer.items()if not k.startswith('_')}


def _attempt(controller, *, hub, grounder, stage, index, description, compiled, output,
        failure, recovery, folder, run_phase, push_monitor,minimum_used_axial=0.,skip_straight=False,
        excluded_candidate_ids=()):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    def write(name,value):(folder/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    monitor=push_monitor
    if monitor is None:return {'decision':'return_A','reason':'No original measured push contract'}
    state=source_state(hub.robot.state())
    relation=monitor._relation(state)
    if relation is None or any(relation.get(k)!=monitor.entry_relation.get(k)for k in ALIGNMENT_PATCH_KEYS):
        return {'decision':'return_A','reason':'The original moving/fixed patch relation is unavailable'}
    if monitor.measured_goal(state)is not None:
        return {'decision':'push_goal_reached','reason':'Same measured object goal already reached'}
    if stage['semantic_plan'].get('hard_constraints'):
        return {'decision':'return_A','reason':'Uninterpreted authored constraints forbid automatic recontact'}
    held=getattr(hub,'carried_surface_reference',None)or{}
    if held.get('validity')=='active'or getattr(hub,'carried_target_id',None)is not None:
        return {'decision':'return_A','reason':'A held object needs an authored contact plan'}
    target=stage['plan']['steps'][index]['target_id']
    artifacts=getattr(grounder,'artifacts',None)
    # latest belongs to the last published A boundary, not necessarily this stop.
    # Use actual finger joints/FK at this exact failure, as the normal compiler.
    from sketchik.robot_geometry import gripper_geometry_in_eef
    full_state=hub.robot.state();ik=hub.executor.ik
    for name,value in zip(full_state['finger_joint_names'],full_state['finger_joint_positions']):
        ik.data.qpos[ik.model.joint(name).qposadr[0]]=value
    origin,rotation=ik.fk(full_state['q'])
    geometry=gripper_geometry_in_eef(ik,origin,rotation,full_state)
    references=getattr(artifacts,'surface_alignment_references',{}).get(target,[])
    if monitor.index>=len(references):return {'decision':'return_A','reason':'No observed contact footprint for original relation'}
    used=max(minimum_used_axial,0.,float((np.asarray(state['position'])-monitor.origin)@monitor.axis))
    try:waypoint=monitor.remaining_waypoint(state,used_axial_travel_m=used)
    except ValueError as exc:return {'decision':'return_A','reason':str(exc)}
    saved=snapshot(hub,state,folder/'stopped')
    # The tracked panel measures object progress. The actual contact may instead
    # be a protruding handle/edge; do not project it onto the panel plane.
    from sketchik.perception import saved_frame
    from sketchik.scene_cloud import frame_points
    from sketchik.observed_clearance import ObservedClearance
    samples=finger_surface_samples(ik,origin,rotation,full_state)
    controls=[*geometry['pad_centres_in_eef_tool_m'],*[s['point']for s in samples]]
    controls_world=Rotation.from_quat(state['quaternion_xyzw']).apply(controls)+np.asarray(state['position'])
    low,high=controls_world.min(axis=0)-.020,controls_world.max(axis=0)+.020
    observed=[];filter=ObservedClearance(hub.executor.ik)
    try:
        for camera in ('agentview','robot0_eye_in_hand'):
            frame=saved_frame(hub.run,saved['observation_id'],camera)
            points,_,_=frame_points(frame)
            near=points[np.all((points>=low)&(points<=high),axis=1)]
            panel=panel_contact_points(relation,references[monitor.index],points)
            points=np.concatenate([near,panel])
            observed.append(points[filter.non_robot_mask(points,hub.robot.state(),margin=.004)])
    finally:filter.set_state(hub.robot.state())
    observed=np.concatenate(observed)
    np.savez_compressed(folder/'current-contact-surfaces.npz',world_xyz_m=observed)
    write('contact-support.json',{'current_source_step':state['step'],'observed_nonrobot_points':len(observed),
        'scope':'Actual visible local surfaces; proximity does not certify part identity or contact.'})
    write('actual-hand-geometry.json',geometry)
    panel=panel_postures(state,relation,references[monitor.index],observed,samples,geometry=geometry)
    local=contact_candidates(state,geometry,relation,references[monitor.index],observed,samples)
    # Fair round-robin: large posture alternatives cannot consume the entire
    # numerical budget before the previously supported local family is tried.
    from itertools import zip_longest
    proposals=[row for pair in zip_longest(local,panel)for row in pair if row is not None]
    write('contact-posture-requests.json',proposals)
    viable=[];began=time.perf_counter();attempts=[]
    policy=stage['plan']['steps'][index]['linear_push']
    # Measured earlier progress permits OFFERING continuation from the actual
    # pose. It does not prove contact is still held or the object goal is done.
    progress=monitor.measured_contact_progress(state)
    if progress is not None and not skip_straight:
        resumed=LinearPush(state,waypoint,policy,monitor.measure)
        pose=resumed.goal_pose()
        try:
            with hub.executor.ik.limit_search(timeout_s=.5):native=hub.executor.prepare_motion([pose])
            viable.append(({'candidate_id':'S0','kind':'continue_straight_from_actual_pose',
                'waypoints':[pose],'measured_prior_progress':progress},native))
            attempts.append({'candidate_id':'S0','IK':'connected'})
        except Exception as exc:
            if type(exc).__name__ not in ('IKError','ValueError'):raise
            attempts.append({'candidate_id':'S0','IK':'unavailable','error_type':type(exc).__name__})
    for row in proposals:
        if row['candidate_id']in excluded_candidate_ids:continue
        if time.perf_counter()-began>=8.:break
        try:
            if row['candidate_id'].startswith('F'):
                from transit_routes import compile_recontact
                native=compile_recontact(hub.executor,row['waypoints'],budget_s=1.2)
                row['native_route_kind']='joint_interpolated_exit_and_reorientation_then_normal_contact_approach'
                row['intermediate_EEF_line_or_Slerp_preserved']=False
            else:
                with hub.executor.ik.limit_search(timeout_s=.6):
                    native=hub.executor.prepare_motion(row['waypoints'])
            endpoint_rotation=Rotation.from_quat(row['waypoints'][-1]['quaternion_xyzw'])
            row['endpoint_tool_axes_world']={'finger_direction':endpoint_rotation.apply([0.,0.,1.]).tolist(),
                'closing_axis':endpoint_rotation.apply([1.,0.,0.]).tolist()}
            viable.append((row,native));attempts.append({'candidate_id':row['candidate_id'],'IK':'connected'})
        except Exception as exc:
            if type(exc).__name__ not in ('IKError','ValueError'):raise
            attempts.append({'candidate_id':row['candidate_id'],'IK':'unavailable','error_type':type(exc).__name__,
                'error':str(exc)})
        if len(viable)>=8:break
    write('preparation.json',{'attempts':attempts,'wall_s':time.perf_counter()-began,'physics_steps':0})
    if not viable:return {'decision':'return_A','reason':'No connected contact-posture proposal'}
    # IK alone says nothing about the wrist/link route. Rank all families using
    # the same frozen depth and all moving robot shapes, with source/self and
    # unknown ownership retained separately. No overlap becomes a hard veto.
    from transit_routes import audit_compiled_routes
    audit_rows=[];by_id={row['candidate_id']:(row,native)for row,native in viable}
    for row,native in viable:
        path=folder/(row['candidate_id']+'-proposed-native.json');write(path.name,native)
        audit_rows.append({**deepcopy(row),'compiled_motion_file':str(path.resolve())})
    ranked,audit=audit_compiled_routes(hub.executor,state,Path(saved['fixture']),[],audit_rows,
        folder/'soft-route-evidence',audit_s=3.)
    shown=diverse_routes(ranked)
    viable=[(row,by_id[row['candidate_id']][1])for row in shown]
    write('route-selection.json',{'ranking':[r['candidate_id']for r in ranked],
        'shown_ids':[r['candidate_id']for r,_ in viable],**audit,'hard_collision_veto':False})
    original_task=(description.get('task_language')or(getattr(artifacts,'handoff',None)or{}).get('task')
        or(getattr(hub.robot,'metadata',None)or{}).get('task_language'))
    context={'original_task':original_task,
        'original_action':deepcopy(stage['semantic_plan']['steps'][stage['locations'][index]['semantic_step_index']]),
        'original_complete_sketch':deepcopy(stage['semantic_plan']),
        'current_expanded_index':index,'completed_original_prefix_indices':list(range(index)),
        'original_later_actions':deepcopy(stage['plan']['steps'][index+1:]),
        'failure':failure,'current_pose':state,'measured_relation':relation,
        'immutable_goal':{'target_id':target,'relation_index':monitor.index,'target_offset_m':monitor.target,
            'push_direction_world':monitor.axis.tolist(),'remaining_max_axial_travel_m':float(np.linalg.norm(waypoint['offset_m']))},
        'candidates':[row for row,_ in viable],'hand_geometry':geometry}
    from fast_semantic import previews
    preview_images=previews(hub.executor,state,Path(saved['fixture']),[
        {'candidate_id':row['candidate_id'],'pre_q':row.get('pre_q',native['planned']['joint_target_final']),
            'witnesses':row.get('witnesses',[])}
        for row,native in viable],folder/'previews',pose_scope='worst inspected native sample; not full coverage')
    request={'prompt':('Select one offered same-object-goal push recovery or defer. The current push stopped; '
        'this is not proof of an IK impossibility or known collision. WORLD XYZ positions are metres, +Z up. '
        'S0, if offered, continues from the actual hand pose because the SAME measured panel previously progressed; '
        'it does not assert that current contact remains or that the object goal is already met. '
        'If a previous_actual_T2_strategy failure is supplied, that strategy was REALLY executed and failed; '
        'use the NEW current images and result, do not assume its earlier contact/progress persisted. '
        'F candidates may move contact to another currently observed point inside the SAME measured panel footprint, '
        'retract, orient the fingertips into that panel normal, and recontact before continuing the SAME object-effect goal. '
        'They do not assume the panel is the handle or fill unseen regions with a solid plane. '
        'Choose F only if changing contact within this surface preserves the original push intention. '
        'F exit and reorientation connect solved full poses by actual joint interpolation; intermediate EEF motion is NOT a Cartesian line or SLERP. '
        'Its final precontact-to-contact approach remains a local Cartesian motion. All native arrays receive the listed sparse whole-arm inspection. '
        'Each offered route has sparse whole-arm inspection evidence; uninspected configurations and hidden surfaces remain unknown. '
        'Compare wrist/palm/link evidence as well as hand position. Cyan envelopes are FK hypotheses on STOP images; '
        'red pixels are observed ownership-unknown witnesses at an inspected route sample, not proven contacts. '
        'P candidates retract, change tilt around a specified LOCAL tool axis, and return the listed pad or finger '
        'collision-surface reference to the same '
        'observed contact footprint. Review the whole hand and subsequent push. '
        'The program then measures the SAME moving/fixed patch pair and pushes toward the SAME offset goal within '
        'the original remaining travel ceiling, using successive actual-entry IK segments without further model calls. '
        'Numeric arrival at an internal segment is NOT completion of the original object goal. '
        'It stops on measured completion, loss of support or stagnation. '
        'Do not change the object, intended effect, gripper events or later sketch. No task success or collision '
        'safety is certified. Earlier completed commands do not certify their intended object effects. '
        'If a prerequisite of the original task VISIBLY conflicts with this interaction, explain and defer; '
        'hidden prior effects remain unknown and are not alone a demand to prove whole-task completion. '
        'Cyan FK centerlines show the candidate contact posture; gray shows the real arm. '
        'Background object pixels are unchanged STOP pixels, not predicted outcomes. '
        'Do not reinterpret a hinged rotation as straight translation. Unknown geometry is unknown. '
        'Return decision=select,candidate_id,reason, or decision=defer,reason.\n'+json.dumps(context,separators=(',',':'),allow_nan=False)),
        'images':[{'path':str((Path(saved['fixture'])/'source-native'/f'{camera}.png').resolve()),
            'label':f'ACTUAL STOP {camera}, step {state["step"]}'}for camera in ('agentview','robot0_eye_in_hand')]+preview_images,
        'max_new_tokens':256}
    write('context.json',context)
    pending=getattr(hub,'active_overlap_request',None);began=time.perf_counter()
    if pending is not None:
        while pending.thread.is_alive():pending.pump();pending.thread.join(.05)
    write('wait-for-A.json',{'wait_s':time.perf_counter()-began,'draft_cancelled':False})
    if hasattr(controller.choose,'bind_robot'):controller.choose.bind_robot(hub)
    seal=record_digest(context)
    reply=controller.choose(request,folder/'model',[row['candidate_id']for row,_ in viable])
    write('choice.json',reply)
    if source_state(hub.robot.state())!=state or record_digest(context)!=seal:raise ValueError('Push repair source changed')
    selected=next(((r,n)for r,n in viable if reply.get('decision')=='select'and r['candidate_id']==reply.get('candidate_id')),None)
    if selected is None:return {'decision':'return_A','reason':reply.get('reason','No selected contact posture')}
    row,native=selected
    def proposal(native,pose,complete,guard=None,kind=None):
        return {'compiled':{'parameters':pose,'compiled_motion':native,'audit':{'compiled_pose':pose},
                    'parameter_source':'unified_T2_same_push_goal'},
                'complete':complete,'stop_condition':guard,'completion_kind':kind}
    if row.get('kind')!='continue_straight_from_actual_pose':
        write('recontact-native.json',native)
        envelope=hand_envelope_points(geometry,samples)
        contact_axis=float(np.asarray(row['contact_world_m'])@monitor.axis)
        sweep={'maximum_observed_hand_advance_m':0.,'maximum_at_source_step':state['step']}
        def observe_sweep(actual):
            world=Rotation.from_quat(actual['quaternion_xyzw']).apply(envelope)+np.asarray(actual['position'])
            advance=max(0.,float(np.max(world@monitor.axis))-contact_axis)
            if advance>sweep['maximum_observed_hand_advance_m']:
                sweep.update(maximum_observed_hand_advance_m=advance,maximum_at_source_step=actual['step'])
            return None
        observe_sweep(state)
        result=run_phase(proposal(native,row['waypoints'][-1],lambda *args:True,observe_sweep),'push_recontact')
        current=source_state(hub.robot.state());now=monitor._relation(current)
        write('actual-recontact-relation.json',{'before':relation,'after':now,'actual_hand_sweep':sweep,
            'remaining_original_axial_travel_m':float(np.linalg.norm(waypoint['offset_m'])),
            'not_a_contact_or_identity_certificate':True})
        if not recontact_relation_supported(relation,now,sweep['maximum_observed_hand_advance_m'],
                float(np.linalg.norm(waypoint['offset_m']))):
            return {'decision':'return_A','reason':'Moving surface changed or became unknown during recontact'}
        if monitor.measured_goal(current)is not None:
            return {'decision':'push_goal_reached','reason':'Same measured object goal reached during recontact'}
        used=max(used,float((np.asarray(current['position'])-monitor.origin)@monitor.axis),
            monitor.first-now['signed_offset_m'])
        waypoint=monitor.remaining_waypoint(current,used_axial_travel_m=used)
        if not result['complete']:
            evidence=recontact_approach_evidence(row,result['output'],current,
                relation['outward_normal_world'],float(np.linalg.norm(waypoint['offset_m'])))
            write('internal-recontact-approach.json',evidence)
            if evidence is None:return {'decision':'return_A','reason':'Actual recontact did not complete or remain on its selected approach corridor',
                '_retry_posture':not skip_straight,'_selected_strategy':row['candidate_id'],
                '_minimum_used_axial':used,'_last_compiled':result['compiled'],'_last_output':result['output']}
    current=source_state(hub.robot.state())
    resumed=LinearPush(current,waypoint,policy,monitor.measure)
    # The same monitor setup used by an original push also applies at this
    # actual new entry. A gap opened by reorientation is not panel stagnation.
    actual_full=hub.robot.state()
    for name,value in zip(actual_full['finger_joint_names'],actual_full['finger_joint_positions']):
        ik.data.qpos[ik.model.joint(name).qposadr[0]]=value
    actual_origin,actual_rotation=ik.fk(actual_full['q'])
    resumed.set_entry_hand_geometry(gripper_geometry_in_eef(ik,actual_origin,actual_rotation,actual_full))
    if resumed.at_entry()is not None:return {'decision':'push_goal_reached','reason':'Original measured effect reached'}
    # Bind the resumed push only after the actual new posture, never from its prediction.
    pose=resumed.goal_pose()
    if row.get('kind')!='continue_straight_from_actual_pose':
        with hub.executor.ik.limit_search(timeout_s=2.):native=hub.executor.prepare_motion([pose])
    write('resumed-push-native.json',native)
    first=proposal(native,pose,lambda *args:True,resumed.check,'measured_push_goal')['compiled']
    count=0
    def dispatch(compiled,*,stop_condition):
        nonlocal count
        count+=1
        result=run_phase(proposal(compiled['compiled_motion'],compiled['parameters'],lambda *args:True,
            stop_condition,'measured_push_goal'),f'resume_original_push_segment_{count:03d}')
        return result['output']
    from sketchik.push_execution import continue_push
    from sketchik.timing import timings_for
    output=dispatch(first,stop_condition=resumed.check)
    compiled,output,report=continue_push(hub.executor,resumed,first,output,dispatch,
        folder/'resumed_segments',robot=hub.robot,timings=timings_for(hub))
    write('resumed-push-result.json',{'output':output,'report':report})
    reached=report.get('status')=='target_reached'and monitor.measured_goal(hub.robot.state())is not None
    return {'decision':'push_goal_reached'if reached else'return_A',
        'reason':'Same measured push goal reached'if reached else'Resumed push stopped: '+report.get('status','unknown'),
        '_retry_posture':(not reached and not skip_straight
            and report.get('status')in('surface_stalled','motion_stalled','departed_authorized_push')),
        '_selected_strategy':row['candidate_id'],'_minimum_used_axial':used,'_last_compiled':{k:v for k,v in compiled.items()if k!='linear_push_monitor'},
        '_last_output':output}
