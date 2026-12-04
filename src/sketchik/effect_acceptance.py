"""Explicit trusted effect review before numeric failure propagates; default off.

A raw failed motion stays failed. A source-bound semantic authorization can end
only its own semantic action and continue original later actions. It certifies
neither collision safety nor task success and never restores a canceled draft.
"""
from copy import deepcopy
from pathlib import Path
import json
from .motion_record import source_state,record_digest

SCHEMA='sketchik.current-effect-authorization.v1'
MOTION={'move','rotate_roll','rotate_pitch','rotate_yaw'}


def stage_identity(stage):
    return record_digest({k:stage[k]for k in ('semantic_plan','plan','source_step','observation_id',
        'selections','conditions','locations','cloud_views')})


def raw_step(receipt):
    return {k:deepcopy(v)for k,v in receipt.items()if k!='semantic_effect_acceptance'}


def _valid_proof(proof,row):
    if not isinstance(proof,dict)or proof.get('schema')!=SCHEMA:return False
    payload={k:v for k,v in proof.items()if k!='authorization_id'}
    state=(row.get('result')or{}).get('state',{})
    return (proof.get('authorization_id')==record_digest(payload)
        and proof.get('raw_step_sha256')==record_digest(raw_step(row))
        and proof.get('source_state_sha256')==record_digest(source_state(state))
        and proof.get('failed_expanded_index')==row.get('expanded_step_index')
        and proof.get('semantic_step_index')==(row.get('location')or{}).get('semantic_step_index')
        and proof.get('assessment',{}).get('effect')=='sufficient'
        and proof.get('original_goal_converged')is False
        and proof.get('task_success_certified')is False)


def accepted_dependency(stage,index,row):
    proof=row.get('semantic_effect_acceptance')or{}
    registry=stage.get('_effect_authorizations',{})
    return (_valid_proof(proof,row)and registry.get(proof['authorization_id'])==proof
        and proof['stage_identity']==stage_identity(stage)
        and index>=proof['original_suffix_start'])


def unresolved_motion_failure(row,receipt):
    from .linear_push import motion_failed
    if not motion_failed(row.get('result',{})):return False
    proof=row.get('semantic_effect_acceptance')or{}
    return not (_valid_proof(proof,row)and proof in receipt.get('effect_authorizations',[]))


def review_failed_move(hub,grounder,stage,outputs,index,receipt,folder):
    reviewer=getattr(grounder,'experimental_effect_reviewer',None)
    if reviewer is None:return None
    result=receipt.get('result')or{};failure=receipt.get('recovery_failure')or{}
    if (receipt.get('primitive')!='move' or result.get('converged')is not False
        or type(result.get('actions'))is not int or result['actions']<=0
        or result.get('stop_evidence')or result.get('episode_ended')or hub.robot.done
        or failure.get('failure_stage','motion')!='motion' or failure.get('executed',True)is not True):return None
    state=source_state(hub.robot.state())
    if source_state(result.get('state',{}))!=state:return None
    semantic=stage['locations'][index]['semantic_step_index'];end=index+1
    while end<len(stage['plan']['steps'])and stage['locations'][end]['semantic_step_index']==semantic:end+=1
    identity=stage_identity(stage);parent_sha=record_digest(receipt)
    token={'source_state':state,'stage_identity':identity,'raw_step_sha256':parent_sha,
        'failed_expanded_index':index,'semantic_step_index':semantic,'original_suffix_start':end,
        'superseded_undispatched_indices':list(range(index+1,end)),
        'permitted_original_suffix_starts':list(range(index+1,end+1))}
    token['token_sha256']=record_digest(token)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/'effect-review-input.json').write_text(json.dumps(token,indent=2,allow_nan=False))
    try:
        answer=reviewer(hub=hub,stage=deepcopy(stage),outputs=deepcopy(outputs),
            failed_receipt=deepcopy(receipt),token=deepcopy(token),folder=folder/'effect-review')
    except Exception as exc:
        answer={'effect':'unknown','reason':f'{type(exc).__name__}: {exc}'}
    if (source_state(hub.robot.state())!=state or stage_identity(stage)!=identity
        or record_digest(receipt)!=parent_sha):
        raise RuntimeError('Effect review changed the actual source, original plan or raw failure')
    (folder/'effect-review-answer.json').write_text(json.dumps(answer,indent=2,allow_nan=False))
    if (not isinstance(answer,dict)or answer.get('effect')!='sufficient'
        or answer.get('review_token_sha256')!=token['token_sha256']
        or not isinstance(answer.get('reason'),str)or not answer['reason'].strip()):return None
    resume=answer.get('resume_from_expanded_index',end)
    if type(resume)is not int or resume not in token['permitted_original_suffix_starts']:return None
    proof={'schema':SCHEMA,'stage_identity':identity,'raw_step_sha256':parent_sha,
        'source_state_sha256':record_digest(state),'source_step':state['step'],
        'failed_expanded_index':index,'semantic_step_index':semantic,'original_suffix_start':resume,
        'superseded_undispatched_indices':list(range(index+1,resume)),
        'current_semantic_action_ended_by_review':resume==end,
        'assessment':{'effect':'sufficient','reason':answer['reason']},
        'model':answer.get('model','unknown'),'provider':answer.get('provider','unknown'),
        'request_sha256':answer.get('request_sha256'),'original_goal_converged':False,
        'task_success_certified':False,'acceptance_physical_steps':0}
    proof['authorization_id']=record_digest(proof)
    stage.setdefault('_effect_authorizations',{})[proof['authorization_id']]=deepcopy(proof)
    (folder/'effect-authorization.json').write_text(json.dumps(proof,indent=2,allow_nan=False))
    return proof
