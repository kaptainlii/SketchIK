"""Trusted in-place 4o effect reviewer; existing geometry and motion stay unchanged."""
from copy import deepcopy
from pathlib import Path
import json,time
from campus_choice import CampusChoice
from child_stage import digest,public
from effect_followthrough import prepare_effect_followthrough,review_request,parse_assessment
from coordinator import snapshot
from sketchik.motion_record import source_state


def compact_held_reference(reference):
    """Only facts consumed by the effect contract; never copy giant raw point arrays."""
    if not isinstance(reference,dict):return None
    from sketchik.motion_record import _json_numbers
    fields=('object_id','source_step','reference_id','grasp_epoch','relation_revision',
        'validity','reference_available','contact_warning','suspension_kind')
    value={key:deepcopy(reference[key])for key in fields if key in reference}
    support=reference.get('visible_support')or{}
    value['visible_support']={key:deepcopy(support[key])for key in
        ('status','testable_points','supported_points','support_fraction')if key in support}
    return _json_numbers(value)


class EffectReviewer:
    def __init__(self,*,choose=None,model='gpt-4o',settings_path=None):
        self.choose=choose if choose is not None else CampusChoice(model=model,settings_path=settings_path,decoder=parse_assessment)

    def __call__(self,*,hub,stage,outputs,failed_receipt,token,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        def unknown(reason):return {'effect':'unknown','reason':reason,'review_token_sha256':token['token_sha256']}
        state=source_state(hub.robot.state());index=token['failed_expanded_index']
        parent={'steps':[*outputs,failed_receipt],'failed_step_index':index,'failed_location':stage['locations'][index],
            'source_step':state['step'],'observation_id':failed_receipt['observation_id'],
            'commands_completed':False,'remaining_suffix_executed':False}
        goal=failed_receipt['result'].get('continuation_goal')or failed_receipt['parameters']
        meta={'source_step':state['step'],'source_state_sha256':digest(state),'original_goal':{
            k:goal[k]for k in ('position','quaternion_xyzw')},'observation_id':parent['observation_id'],
            'candidate_manifest_sha256':token['token_sha256']}
        held=compact_held_reference(getattr(hub,'carried_surface_reference',None))
        proposal=prepare_effect_followthrough(stage['semantic_plan'],stage,parent,state,meta,held_reference=held)
        (folder/'eligibility.json').write_text(json.dumps(proposal,indent=2,allow_nan=False))
        if proposal['decision']not in ('prepared','review_only'):return unknown(proposal.get('reason','Unsupported original effect scope'))
        stopped=snapshot(hub,state,folder/'stopped');images=[]
        before=hub.run/'observations'/stage['observation_id']
        for camera in ('agentview','robot0_eye_in_hand'):
            file=before/(camera+'.png')
            if file.exists():images.append({'path':str(file.resolve()),'label':f'BEFORE this original action: {camera}, source step {stage["source_step"]}; historical, not current'})
        for camera in ('agentview','robot0_eye_in_hand'):
            images.append({'path':str((folder/'stopped/source-native'/(camera+'.png')).resolve()),
                'label':f'CURRENT stop: {camera}, source step {state["step"]}'})
        task=getattr(hub,'task_language',None)or getattr(hub.robot,'metadata',{}).get('task_language')or stage['semantic_plan']['subtask']
        request=review_request(proposal,stage['semantic_plan'],images,task)
        # Keep high-A and recovery API requests serial without canceling the
        # still-valid draft. Pump a real owner-thread pause if A needs recovery.
        pending=getattr(hub,'active_overlap_request',None);began=time.perf_counter()
        if pending is not None:
            while pending.thread.is_alive():
                pending.pump();pending.thread.join(.05)
        (folder/'wait-for-A.json').write_text(json.dumps({'wait_s':time.perf_counter()-began,
            'pending_request_observed':pending is not None,'draft_cancelled':False}))
        if hasattr(self.choose,'bind_robot'):self.choose.bind_robot(hub)
        choice=self.choose(request,folder/'model',[])
        if source_state(hub.robot.state())!=state:raise RuntimeError('Physical state changed during effect review')
        if choice.get('effect')not in ('sufficient','incomplete','unknown'):return unknown(choice.get('reason','Invalid completed review'))
        return {'effect':choice['effect'],'reason':choice['reason'],'review_token_sha256':token['token_sha256'],
            'request_sha256':choice.get('request_sha256'),'model':choice.get('model','unknown'),
            'provider':choice.get('provider','unknown')}
