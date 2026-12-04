"""Read-only construction on original stopped archives, no model/IK/physics.

Every proposal is UNREVIEWED. No synthetic B acceptance is used on real cases.
Task numbers choose archived fixtures only; the constructor has no task rules.
"""
from pathlib import Path
import hashlib,json,sys,shutil,time

HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT/'src'),str(HERE),str(BASE/'live_recovery')]
from child_stage import digest,public
from sketchik.motion_record import source_state
from effect_followthrough import prepare_effect_followthrough,review_request

OUT=Path('/media/wsqlab/Expansion/wsqlab_home/sketchik-artifacts/effect-followthrough-archive-audit-20261201-v4')
INPUTS={}
def read(path):
    p=Path(path);data=p.read_bytes();INPUTS[str(p.resolve())]=hashlib.sha256(data).hexdigest();return json.loads(data)
def save(path,value):
    p=OUT/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def find_stage(run,receipt):
    source=receipt['steps'][0]['result'].get('tracking',{}).get('source_step_start')
    choices=[]
    for p in (run/'execution').glob('subtask_*/binding/stage_binding.json'):
        stage=read(p)
        if source is not None and stage['source_step']!=source:continue
        if (len(stage['plan']['steps'])>receipt['failed_step_index'] and
            stage['locations'][receipt['failed_step_index']]==receipt['failed_location']):choices.append((p,stage))
    if len(choices)>1:
        actual_id=receipt['steps'][-1]['result'].get('compiled_motion_id')
        matched=[]
        for p,stage in choices:
            native=p.parent.parent/f'step_{receipt["failed_step_index"]:02d}'/'compiled_motion.json'
            if native.exists()and read(native).get('artifact_id')==actual_id:matched.append((p,stage))
        choices=matched
    assert len(choices)==1,[(str(p),s['source_step'])for p,s in choices]
    return choices[0]


def request(proposal,plan,images,task):
    return review_request(proposal,plan,images,task)


def main():
    OUT.mkdir(exist_ok=False);(BASE/OUT.name).symlink_to(OUT,target_is_directory=True)
    definitions=[]
    run=BASE/'fresh-task3-campus-fast-route-20261201-v1/trial'
    case=run/'experimental_local_recovery/parent_010_step_3171';receipt=read(case/'parent-failure.json');context=read(case/'context.json')
    path,stage=find_stage(run,receipt)
    definitions.append(('closed_contact_no_suffix',run,path,stage,receipt,context['actual_robot_state'],context['last_dispatched_absolute_goal'],None,case/'stopped/source-native'))
    run=BASE/'fresh-task9-campus-A-only-20261201-v1/trial';receipt=read(run/'agent_public/receipts/batch_004.json')
    path,stage=find_stage(run,receipt);last=receipt['steps'][-1];state=source_state(last['result']['state']);goal=last['result'].get('continuation_goal')or last['parameters']
    observations=[]
    for p in (run/'observations').glob('*/observation.json'):
        ob=read(p)
        if ob['source_step']==state['step']:observations.append(p.parent)
    assert len(observations)==1
    definitions.append(('carried_place_remaining_waypoint',run,path,stage,receipt,state,{k:goal[k]for k in ('position','quaternion_xyzw')},None,observations[0]))
    for label,old,run,stage_path,case_path in [
        ('drawer_placement_then_open','release-micro-1351-live-v1',BASE/'fresh-task3-direct-v1/completed-evidence/original',BASE/'release-micro-1351-inputs-v1/execution/subtask_01/binding/stage_binding.json',BASE/'fresh-task3-direct-v1/completed-evidence/original/experimental_local_recovery/parent_002_step_1351'),
        ('stove_placement_then_open','release-micro-1970-live-v1',None,None,None)]:
        if run is None:
            # The old preparation manifest records its source run explicitly.
            provenance=read(BASE/old/'original-input-provenance.json')
            files=list(provenance['original_files_sha256'])
            metadata_path=next(Path(x)for x in files if x.endswith('/metadata.json'))
            run=metadata_path.parent
            case_path=next(Path(x).parent for x in files if x.endswith('/parent-failure.json'))
            stage_path=BASE/'release-micro-1970-live-v1/inputs/execution/subtask_05/binding/stage_binding.json'
            if not stage_path.exists():
                receipt=read(case_path/'parent-failure.json');stage_path,stage=find_stage(run,receipt)
        receipt=read(case_path/'parent-failure.json');context=read(case_path/'context.json');stage=read(stage_path)
        held=read(BASE/old/'CURRENT-native-held-reference.json')
        definitions.append((label,run,stage_path,stage,receipt,context['actual_robot_state'],context['last_dispatched_absolute_goal'],held,BASE/old/'entrance'))
    run=ROOT/'.runtime/ordinary-seed0-20261127-ozdt419c/task0/run'
    path=run/'execution/subtask_03/binding/stage_binding.json'
    stage=read(path);receipt=read(run/'agent_public/receipts/batch_004.json')
    state=source_state(read(run/'observations/obs_00020/observation.json')['state'])
    last=receipt['steps'][-1];goal=last['result'].get('continuation_goal')or last['parameters']
    definitions.append(('basket_placement_then_open',run,path,stage,receipt,state,
        {k:goal[k]for k in ('position','quaternion_xyzw')},None,run/'observations/obs_00020'))
    outputs=[]
    for label,run,path,stage,receipt,state,goal,held,image_folder in definitions:
        meta={'source_step':state['step'],'source_state_sha256':digest(public(state)),
            'candidate_manifest_sha256':digest({'label':label,'original_receipt':digest(public(receipt))}),
            'original_goal':goal,'observation_id':receipt.get('observation_id')}
        result=prepare_effect_followthrough(stage['semantic_plan'],stage,receipt,state,meta,held_reference=held)
        save(Path(label)/'UNREVIEWED-proposal.json',result)
        images=[]
        for i,cam in enumerate(('agentview','robot0_eye_in_hand'),1):
            candidates=[image_folder/(cam+'.png'),image_folder/(cam+'-actual.png')]
            file=next((p for p in candidates if p.exists()),None)
            assert file is not None,(label,image_folder)
            INPUTS[str(file.resolve())]=hashlib.sha256(file.read_bytes()).hexdigest()
            images.append({'path':str(file.resolve()),'label':f'Image {i}: actual stopped {cam}, source step {state["step"]}; no future outcome image'})
        metadata=read(run/'metadata.json')
        if result['decision']in ('prepared','review_only'):save(Path(label)/'request-NOT-SENT.json',request(result,stage['semantic_plan'],images,metadata['task_language']))
        row={'case':label,'source_step':state['step'],'proposal_decision':result['decision'],
             'reason':result.get('reason'),'superseded_current_action_points':result.get('unexecuted_points_of_current_action'),
             'retained_original_indices':result.get('retained_later_original_indices'),
             'requires_B_review':result.get('requires_effect_review'),
             'new_physics_steps':0,'new_model_calls':0,'original_goal_converged':False,'whole_task_success_certified':False}
        outputs.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
    save(Path('result.json'),{'cases':outputs,'source_input_sha256':INPUTS,'model_calls':0,'new_physics_steps':0,
        'interpretation':'Structural preparation only. No real case has a new sufficient assessment or execution approval.'})
    snapshot=OUT/'source-snapshot';snapshot.mkdir()
    for p in HERE.glob('*.py'):shutil.copy2(p,snapshot/p.name)
    save(Path('all-files-sha256.json'),{str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in OUT.rglob('*')if p.is_file()})

if __name__=='__main__':main()
