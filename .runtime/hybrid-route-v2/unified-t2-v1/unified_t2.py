"""One pre-failure T2: accept current effect, repair same goal, or return A.

Uses the existing numerical route pool/native provider. No gripper event or
future original action is invented here; the parent executor owns its suffix.
"""
from copy import deepcopy
from pathlib import Path
import json,time
import numpy as np
from child_stage import digest,full_pose,child_contract
from campus_choice import CampusChoice
from coordinator import snapshot,compile_self_motion,actual_hold_guard,phase_complete,compile_actual_approach,approach_complete
from native_provider import NativeProvider
from sketchik.motion_record import source_state,record_digest
from sketchik.effect_acceptance import stage_identity


def effect_proposal(stage,index,state,goal,held):
    plan=stage['semantic_plan'];semantic=stage['locations'][index]['semantic_step_index'];end=index+1
    while end<len(stage['plan']['steps'])and stage['locations'][end]['semantic_step_index']==semantic:end+=1
    if plan.get('hard_constraints'):return None
    later=stage['plan']['steps'][end:]
    # A failed approach is not complete merely because its later plan is intact.
    # The supported semantic substitution here is placement -> original OPEN.
    # Contact pushing has a separate measured effect goal; no empty suffix vote.
    if not later:return None
    next_action=later[0]
    if next_action['primitive']!='set_gripper'or next_action.get('command')!='open':return None
    owner=next_action.get('target_id');expected=stage['plan']['steps'][index].get('target_id')
    if owner!=expected or (held and held.get('object_id')not in (None,owner)):return None
    current=stage['plan']['steps'][index]
    if current.get('grasp_pose_slack')is not None:return None
    error=float(np.linalg.norm(np.asarray(state['position'])-goal['position']))
    from scipy.spatial.transform import Rotation
    angle=float(np.rad2deg((Rotation.from_quat(state['quaternion_xyzw'])*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude()))
    for bound in current.get('endpoint_slack',[]):
        if bound['waypoint_index']==stage['locations'][index]['waypoint_index']:
            if error>bound['max_position_m']or angle>bound.get('max_rotation_deg',0.):return None
    return {'current_semantic_step_index':semantic,'original_current_action':deepcopy(plan['steps'][semantic]),
        'source_step':state['step'],'unexecuted_points_of_current_action':list(range(index+1,end)),
        'original_goal':deepcopy(goal),'measured_actual_pose':full_pose(state),
        'decision':'prepared'if later else'review_only','old_goal_reached':False}


def original_suffix_proposals(stage,index,state,goal):
    """Only pre-existing later points inside the SAME move, never new events.

    A skipped numeric point remains failed. The model must judge the original
    interaction and suffix, rather than declaring a still-valid plan complete.
    """
    plan=stage['semantic_plan'];current=stage['plan']['steps'][index]
    if plan.get('hard_constraints')or current.get('grasp_pose_slack')is not None:return {}
    from scipy.spatial.transform import Rotation
    error=float(np.linalg.norm(np.asarray(state['position'])-goal['position']))
    angle=float(np.rad2deg((Rotation.from_quat(state['quaternion_xyzw'])*Rotation.from_quat(goal['quaternion_xyzw']).inv()).magnitude()))
    for bound in current.get('endpoint_slack',[]):
        if bound['waypoint_index']==stage['locations'][index]['waypoint_index']:
            if error>bound['max_position_m']or angle>bound.get('max_rotation_deg',0.):return {}
    semantic=stage['locations'][index]['semantic_step_index'];end=index+1
    while end<len(stage['plan']['steps'])and stage['locations'][end]['semantic_step_index']==semantic:end+=1
    return {f'C{j}':dict(resume_from_expanded_index=j,
        skipped_unexecuted_indices=list(range(index+1,j)),
        retained_original_indices=list(range(j,len(stage['plan']['steps']))),
        current_numeric_goal_reached=False,gripper_events_unchanged=True,
        later_relative_EEF_expressions_bind_only_at_actual_entry=True)
        for j in range(index+1,end)}


def native_stage(parent,index,state,observation_id,goal,manifest_hash):
    """Private two-phase preparation contract; never execute another parent suffix."""
    original=deepcopy(parent['plan']['steps'][index]);oldloc=deepcopy(parent['locations'][index])
    plan={'source_step':state['step'],'subtask':'Repair the same original current goal','steps':[deepcopy(original),deepcopy(original)],
        'hard_constraints':deepcopy(parent['semantic_plan'].get('hard_constraints',[]))}
    locations=[{'semantic_step_index':i,'waypoint_index':0,'grounding_source_step':state['step'],
        'original_location':deepcopy(oldloc),'original_expanded_step_index':index,'native_recovery_phase':phase}
        for i,phase in enumerate(('self_motion','approach'))]
    proof={'source_state_sha256':digest(state),'candidate_manifest_sha256':manifest_hash,'original_goal':deepcopy(goal),
        'internal_indices':[0,1],'original_suffix_start':2,'original_failed_result_unchanged':True}
    stage={'semantic_plan':deepcopy(plan),'plan':deepcopy(plan),'source_step':state['step'],'observation_id':observation_id,
        'selections':[full_pose(state),deepcopy(goal)],'conditions':[{'kind':'always'},{'kind':'previous_motion_converged'}],
        'locations':locations,'frozen_packets':[deepcopy(parent['frozen_packets'][index])for _ in range(2)],
        'cloud_views':[deepcopy(parent['cloud_views'][index])for _ in range(2)],'execution_receipts':[],
        'needs_observation':False,'child_recovery':proof}
    proof['frozen_child_contract_sha256']=digest(child_contract(stage));return stage


class UnifiedT2:
    def __init__(self,route_backend,*,choose=None,transit_routes=False):
        self.routes=route_backend
        self.choose=choose if choose is not None else CampusChoice(model='gpt-4o')
        self.accepted={}
        self.transit_routes=transit_routes

    def _key(self,stage,index,state):return (stage_identity(stage),index,record_digest(source_state(state)))

    def effect_review(self,*,hub,stage,outputs,failed_receipt,token,folder):
        # Consume the ONE already completed T2 decision. This does not call B.
        value=self.accepted.pop(self._key(stage,token['failed_expanded_index'],hub.robot.state()),None)
        if value is None:return {'effect':'unknown','reason':'Unified T2 did not authorize current-effect acceptance',
            'review_token_sha256':token['token_sha256']}
        return {**value,'effect':'sufficient','review_token_sha256':token['token_sha256']}

    def __call__(self,*,hub,grounder,stage,index,description,compiled,output,failure,recovery,folder,run_phase,push_monitor=None):
        if 'linear_push'in stage['plan']['steps'][index]:
            from push_recovery import run
            return run(self,hub=hub,grounder=grounder,stage=stage,index=index,description=description,
                compiled=compiled,output=output,failure=failure,recovery=recovery,folder=folder,
                run_phase=run_phase,push_monitor=push_monitor)
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        def write(name,value):(folder/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        state=source_state(hub.robot.state());identity=stage_identity(stage)
        goal=full_pose(output.get('continuation_goal')or compiled['parameters'])
        held=getattr(hub,'carried_surface_reference',None)or{}
        c0=effect_proposal(stage,index,state,goal,held)
        suffixes=original_suffix_proposals(stage,index,state,goal)
        frozen=snapshot(hub,state,folder/'stopped');images=[]
        before=hub.run/'observations'/stage['observation_id']
        for camera in ('agentview','robot0_eye_in_hand'):
            p=before/(camera+'.png')
            if p.exists():images.append({'path':str(p.resolve()),'label':f'BEFORE current original action, {camera}; historical not current'})
        for camera in ('agentview','robot0_eye_in_hand'):
            path=folder/'stopped/source-native'/(camera+'.png')
            calibrated=path.with_suffix('.npz')
            if calibrated.exists():
                from PIL import Image
                from sketchik.image_axes import annotate_world_axes
                with np.load(calibrated)as frame:
                    rgb,axes=annotate_world_axes(np.asarray(Image.open(path).convert('RGB')),
                        frame['world_from_camera'],compact=True,
                        source_identity={'observation_id':frozen['observation_id'],'camera':camera})
                display=folder/(camera+'-current-world-compass.png');Image.fromarray(rgb).save(display)
                write(camera+'-current-world-compass.json',axes);path=display
            images.append({'path':str(path.resolve()),'label':f'CURRENT STOP {camera}, step {state["step"]}; calibrated compass shows world directions only, not a new observation. Original RGB-D retained.'})
        local=np.asarray(held.get('local_xyz_m',[])if held.get('validity')=='active'else[],float)
        if not local.size:local=np.empty((0,3))
        manifest,rows=self.routes.generate(hub.executor,state,goal,Path(frozen['fixture']),local,folder/'proposals',audit_budget_s=1.)
        manifest_hash=record_digest(manifest);route_ids=list(manifest.get('display_candidate_ids',[]))[:2]
        detours=[];detour_seal=None
        if self.transit_routes and not stage['semantic_plan'].get('hard_constraints'):
            from transit_routes import generate
            detour_manifest,_=generate(hub.executor,state,goal,Path(frozen['fixture']),local,folder/'transit-proposals')
            detours=detour_manifest['shown_rows']
            detour_seal=record_digest(detour_manifest)
            if detours:
                from fast_semantic import previews
                images.extend(previews(hub.executor,state,Path(frozen['fixture']),detours,
                    folder/'transit-previews',pose_scope='transit midpoint; exact original final goal'))
        ids=(['C0']if c0 is not None else[])+list(suffixes)+route_ids+[r['candidate_id']for r in detours]
        if not ids:return {'decision':'return_A','reason':'No eligible current-effect or connected native route'}
        plan=stage['semantic_plan'];semantic=stage['locations'][index]['semantic_step_index']
        context={'original_task':description.get('task_language')or(getattr(hub.robot,'metadata',None)or{}).get('task_language'),
            'current_action':deepcopy(plan['steps'][semantic]),'original_later_actions':deepcopy(plan['steps'][semantic+1:]),
            'original_constraints':deepcopy(plan.get('hard_constraints',[])),
            'actual_measured_EEF_pose':full_pose(state),'last_actually_dispatched_EEF_goal':goal,
            'EEF_position_error_m':output.get('position_error_m'),'EEF_rotation_error_deg':output.get('rotation_error_deg'),
            'failure_cause':'not_determined','reported_failure':{k:deepcopy(v)for k,v in failure.items()if k!='actual_motion'},
            'measured_motion_progress':deepcopy(output.get('motion_progress')),
            'original_waypoints_of_current_action':[
                deepcopy(stage['selections'][i])for i,loc in enumerate(stage['locations'])if loc['semantic_step_index']==semantic],
            'candidate_ids':ids,'C0':c0,'original_suffix_options':suffixes,'failed_expanded_index':index,
            'original_current_action_expanded_indices':[i for i,loc in enumerate(stage['locations'])if loc['semantic_step_index']==semantic],
            'routes':[{k:deepcopy(r[k])for k in ('candidate_id','kind','brief_route','brief_open')if k in r}
                for r in manifest.get('shown_rows',[])if r['candidate_id']in route_ids],
            'transit_routes':[{k:deepcopy(r[k])for k in ('candidate_id','kind','brief_route','waypoints','world_offset_m')}
                for r in detours]}
        images.extend(deepcopy(getattr(self.routes,'extra_images',[])))
        prompt=('You are the single Tier-2 recovery decision maker. Ordinary same-target Tier-1 did not converge. '
            'Choose ONE offered candidate ID or defer; do not create a new pose or gripper event. '
            'All positions/offsets are metres in WORLD XYZ; +Z is up. The compass uses actual camera calibration; it is not a selectable surface. '
            'Separate semantic continuation (C options) from numeric goal repair (N/D routes). '
            'Numeric non-convergence triggers this review; it does NOT establish that the intended object interaction is unfinished. '
            'A C option does NOT try to reach the old numeric target. Judge whether skipping it preserves the authored interaction and exact remaining suffix. '
            'Do not reject C solely for the reported EEF residual or for unknown/overlap evidence on the DIFFERENT hypothetical N/D routes. '
            'Those route inspections apply only to those proposed routes, not to an untouched original suffix. '
            'A numeric waypoint serves the original interaction; do not invent a precision requirement beyond the authored constraints. '
            'C0, only if offered, ends the CURRENT semantic action at the actual stop and permits only its exact ORIGINAL later actions. '
            'Other C-number options keep a specified ORIGINAL unexecuted suffix inside this same move, including its original withdrawal if present. '
            'They skip only the failed point and listed now-unnecessary points, never a gripper event, completed action, or a point you invent. '
            'Choose one only when the actual stopped state and original intent support skipping those points AND executing that exact suffix. '
            'The unchanged existence of the remaining plan is not evidence that the skipped target is unnecessary. '
            'Review the current interaction, the original relative offsets and their directions, not just whether the plan still looks valid. '
            'It does not claim numeric convergence, prior subtask completion, hidden contacts, or full task success. '
            'If OPEN is actually next, the object should still be held now; judge whether releasing HERE and original withdrawal preserve intent, not whether release already happened. '
            'Do not invent a support-touch or release-height requirement. For other current actions judge their own intent, not unrelated earlier objects. '
            'An N route changes arm posture while retaining the complete current hand pose, then returns to the SAME original absolute goal. '
            'A D transit route temporarily leaves the original line through two displaced full-pose points and reaches that SAME final full pose. '
            'Choose a D route only if those temporary movements preserve the current action: do not disengage an interaction that must maintain contact. '
            'No route changes the final hand contact pose or an original gripper event. Neither can fix an inherently wrong endpoint. '
            'The N route later approach is compiled only from the real resulting posture; D arrays are already sealed from the actual STOP. '
            'FK previews retain STOP object pixels and are not predicted task outcomes or a collision certificate. '
            'Unknown geometry is unknown, not free space. A position error is an EEF residual, not a drawer gap or release distance. '
            'Do not replay completed actions or alter the original later actions. If no offered option has a supported meaning, defer. '
            'Return through the recovery tool: decision=select with candidate_id and reason, or decision=defer and reason.\n'+
            json.dumps(context,ensure_ascii=False,separators=(',',':'),allow_nan=False))
        request={'prompt':prompt,'images':images,'max_new_tokens':256,'max_input_tokens':11000,'seed':139}
        write('context.json',context);write('current-effect-eligibility.json',c0)
        seals={'stage':identity,'source':state,'request':record_digest(request),'manifest':manifest_hash,'transit_manifest':detour_seal}
        write('pre-choice-seal.json',seals)
        pending=getattr(hub,'active_overlap_request',None);began=time.perf_counter()
        if pending is not None:
            while pending.thread.is_alive():pending.pump();pending.thread.join(.05)
        write('wait-for-A.json',{'wait_s':time.perf_counter()-began,'draft_cancelled':False})
        if hasattr(self.choose,'bind_robot'):self.choose.bind_robot(hub)
        choice=self.choose(request,folder/'model',ids);write('model-choice.json',choice)
        if (source_state(hub.robot.state())!=state or stage_identity(stage)!=identity
            or record_digest(manifest)!=manifest_hash or record_digest(request)!=seals['request']):
            raise RuntimeError('Unified T2 source or candidate boundary changed')
        if choice.get('decision')!='select':return {'decision':'return_A','reason':choice.get('reason','No selected strategy')}
        selected=choice.get('candidate_id')
        if selected=='C0'and c0 is not None:
            self.accepted[self._key(stage,index,state)]={k:choice.get(k)for k in ('reason','model','provider','request_sha256')}
            return {'decision':'accept_current','reason':choice['reason']}
        if selected in suffixes:
            self.accepted[self._key(stage,index,state)]={**{k:choice.get(k)for k in ('reason','model','provider','request_sha256')},
                'resume_from_expanded_index':suffixes[selected]['resume_from_expanded_index']}
            return {'decision':'accept_current','reason':choice['reason']}
        detour=next((r for r in detours if r['candidate_id']==selected),None)
        if detour is not None:
            if record_digest(detour_manifest)!=detour_seal:raise RuntimeError('Transit manifest changed')
            from transit_routes import prepare
            result=run_phase(prepare(hub.executor,state,detour),'same_goal_transit_detour')
            return {'decision':'repaired'if result['complete']else'return_A',
                'reason':'Selected detour restored the original full goal'if result['complete']else'Actual selected transit detour did not converge'}
        if selected not in route_ids:return {'decision':'return_A','reason':'Unknown strategy ID'}
        row=next(r for r in rows if r['candidate_id']==selected)
        private=native_stage(stage,index,state,frozen['observation_id'],goal,manifest_hash)
        write('private-native-preparation.json',private)
        provider=NativeProvider(hub.executor,manifest,selected,Path(row['phase1_native_file']).read_bytes(),state,
            expected_manifest_sha256=manifest_hash,compile_self_motion=compile_self_motion,
            actual_hold_guard=actual_hold_guard,phase_complete=phase_complete,
            compile_actual_approach=compile_actual_approach,approach_complete=approach_complete,
            on_actual_pre=lambda actual,path:snapshot(hub,actual,path))
        for phase,label in enumerate(('self_motion','original_goal_approach')):
            current=source_state(hub.robot.state())
            proposal=provider.prepare(private,phase,{'source_step':current['step']},folder/f'phase_{phase}')
            result=run_phase(proposal,label)
            if not result['complete']:return {'decision':'return_A','reason':f'Actual {label} did not complete'}
            private['execution_receipts'].append({'primitive':'move','result':deepcopy(result['output']),'completed':True})
        return {'decision':'repaired','reason':'Selected native route actually restored the original full goal'}
