"""Offline, opt-in construction of an effect-based continuation for B review.

No model, IK, robot or dispatcher. A numeric miss remains a numeric miss.
If B accepts the CURRENT semantic action's effect, continue the original later
actions directly. No replacement move or synthetic convergence is inserted.
No authored suffix means review information for the same A, never invented
withdrawal, revived async drafts, or automatic whole-task completion.
"""
from copy import deepcopy
import json

from child_stage import build_child_stage,child_contract,digest,full_pose,public,motion_source
from terminal_child import _goal_difference

MOTION = {'move', 'rotate_roll', 'rotate_pitch', 'rotate_yaw'}


def _defer(reason):
    return {'decision':'defer','reason':reason,'actions':0,'construction_physical_steps':0}


def _held_for_original_open(reference,owner,state):
    if not isinstance(reference,dict):raise ValueError('Current held relation required before original OPEN')
    if (reference.get('source_step')!=state['step'] or reference.get('object_id')!=owner
        or reference.get('reference_available')is not True or reference.get('validity')!='active'
        or not reference.get('reference_id') or type(reference.get('grasp_epoch'))is not int
        or type(reference.get('relation_revision'))is not int or reference.get('contact_warning')
        or reference.get('suspension_kind') or reference.get('visible_support',{}).get('status')=='contradicted'
        or state['gripper_command']!=1.):
        raise ValueError('Original same-object, same-source active holding premise is unavailable')


def prepare_effect_followthrough(plan,binding,receipt,state,metadata,*,held_reference=None):
    """Seal a proposal BEFORE a model review; never accept its effect ourselves."""
    try:
        checked=build_child_stage(plan,binding,receipt,state,metadata)
        if checked['decision']!='prepared':return _defer(checked['reason'])
        if plan.get('hard_constraints'):return _defer('Uninterpreted hard constraints remain with the same A')
        failed=receipt['failed_step_index'];semantic=binding['locations'][failed]['semantic_step_index']
        steps=binding['plan']['steps'];end=failed+1
        while end<len(steps)and binding['locations'][end]['semantic_step_index']==semantic:end+=1
        superseded=list(range(failed+1,end))
        base={'source_state_sha256':digest(public(state)),'source_step':state['step'],
              'observation_id':metadata.get('observation_id',receipt.get('observation_id')),
              'parent_receipt_sha256':digest(public(receipt)),
              'current_semantic_step_index':semantic,
              'original_current_action':deepcopy(plan['steps'][semantic]),
              'original_hard_constraints':deepcopy(plan.get('hard_constraints',[])),
              'original_goal':deepcopy(metadata['original_goal']),
              'original_goal_converged':False,'whole_task_success_certified':False,
              'current_effect_program_certified':False,'construction_physical_steps':0,
              'requires_effect_review':True,
              'unexecuted_points_of_current_action':superseded,
              'retained_later_original_indices':list(range(end,len(steps))),
              'original_suffix_references':deepcopy(binding['selections'][end:])}
        if end==len(steps):
            proposal={**base,'decision':'review_only','actions':0,
                'meaning':'Assess current action effect for the same A; no original subsequent action exists. No robot motion or automatic finish is proposed.'}
            proposal['proposal_sha256']=digest(proposal);return proposal
        released=False
        for action,selection,condition in zip(steps[end:],binding['selections'][end:],binding['conditions'][end:]):
            if action.get('primitive')=='set_gripper'and action.get('command')=='close':
                return _defer('Grasp readiness/targeted CLOSE requires a separate supported recovery contract')
            if action.get('primitive')=='set_gripper'and action.get('command')=='open':
                if action.get('target_id')!=steps[failed].get('target_id'):
                    return _defer('Original OPEN belongs to a different object')
                if (isinstance(held_reference,dict)and held_reference.get('reference_available')is True
                    and held_reference.get('object_id')!=action.get('target_id')):
                    return _defer('Current supplied held identity conflicts with the original OPEN')
                released=True
            if action.get('primitive')=='move'and selection.get('reference')in ('held_center','held_bottom'):
                if released:return _defer('A future held-coordinate reference cannot survive the original OPEN')
                _held_for_original_open(held_reference,action.get('target_id'),state)
            if condition is not None and (not isinstance(condition,dict)or set(condition)-{'kind'}or condition.get('kind','always')not in ('always','previous_motion_converged')):
                return _defer('Unresolved original suffix condition requires the same A')
        failed_action=steps[failed]
        if failed_action.get('grasp_pose_slack') is not None:
            return _defer('Original grasp patch constraints need separate evidence')
        position_error,angle_error=_goal_difference(state,metadata['original_goal'])
        for bound in failed_action.get('endpoint_slack',[]):
            if bound['waypoint_index']==binding['locations'][failed]['waypoint_index']:
                if position_error>bound['max_position_m'] or angle_error>bound.get('max_rotation_deg',0.):
                    return _defer('Actual stop exceeds the original explicit waypoint bounds')
        # The common constructor validates parent identity and strips old runtime
        # caches. Discard BOTH hypothetical native moves and every remaining
        # point of the accepted semantic action; retain only later authored actions.
        stage=checked['stage'];proof=stage['child_recovery']
        keep=list(range(2+len(superseded),len(stage['plan']['steps'])))
        stage['plan']['steps']=[stage['plan']['steps'][i]for i in keep]
        for name in ('locations','selections','conditions','frozen_packets','cloud_views'):
            stage[name]=[stage[name][i]for i in keep]
        child_plan=deepcopy(plan);child_plan['source_step']=state['step']
        child_plan['steps']=deepcopy(plan['steps'][semantic+1:])
        stage['semantic_plan']=deepcopy(child_plan)
        stage['plan']={**deepcopy(child_plan),'steps':stage['plan']['steps']}
        changes=[];seen_motion=False;mapping=[]
        for i,(action,loc) in enumerate(zip(stage['plan']['steps'],stage['locations'])):
            old=loc['original_expanded_step_index']
            loc['semantic_step_index']=loc['original_location']['semantic_step_index']-semantic-1
            condition=binding['conditions'][old]
            opening=action['primitive']=='release' or (action['primitive']=='set_gripper' and action.get('command')=='open')
            default='previous_motion_converged' if opening and old>0 else 'always'
            kind=(condition or {}).get('kind',default)
            if kind=='previous_motion_converged' and not seen_motion:
                # This is a distinct, source-bound semantic authorization, NEVER
                # a fabricated converged receipt. Only this leading dependency
                # is replaced; dependencies on later actual moves remain intact.
                stage['conditions'][i]={'kind':'always'}
                changes.append({'child_expanded_index':i,'original_expanded_index':old,
                    'original_condition':deepcopy(condition),'original_effective_kind':kind,
                    'replacement_condition':{'kind':'always'},
                    'authority':'B_accepts_current_semantic_effect_at_exact_source'})
            mapping.append({'child_expanded_index':i,'original_expanded_step_index':old})
            seen_motion=seen_motion or action['primitive']in MOTION
        proof.update(schema='sketchik.child-effect-followthrough-proposal.v2',
            expanded_mapping=mapping,internal_indices=[],original_suffix_start=0,
            requires_effect_review=True,effect_status='not_reviewed',
            superseded_undispatched_same_semantic_indices=superseded,
            original_failed_result_unchanged=True,original_goal_converged=False,
            effect_program_certified=False,whole_task_success_certified=False,
            acceptance_physical_steps=0,requires_actual_new_target_convergence_before_suffix=False,
            original_later_actions_unchanged=True,condition_interpretations=changes,
            conditions_scope='Only leading dependencies on the accepted action are replaced by explicit B effect authorization; later actual-motion dependencies remain unchanged.',
            explicit_condition_interpretation='Raw numeric failure remains. A source-bound B sufficient judgment accepts only the current semantic effect and authorizes the retained original suffix, without a new move or invented convergence.')
        proof['frozen_child_contract_sha256']=digest(child_contract(stage))
        proposal={**base,'decision':'prepared','plan':child_plan,'stage':stage,
                  'superseded_same_action_indices':superseded,
                  'holding_evidence':deepcopy(held_reference)if held_reference is not None else{'status':'not_supplied'},
                  'holding_premise':'No attachment is certified. Active held geometry is required only by a retained held-coordinate selection. Original OPEN and EEF withdrawal do not query suspended object coordinates.',
                  'plan_sha256':digest(child_plan),'stage_sha256':digest(stage),
                  'meaning':'Unselected current-effect proposal. If B accepts, the first new physical action is the first retained original action; there is no replacement move.'}
        proposal['proposal_sha256']=digest(proposal);return proposal
    except (KeyError,ValueError,TypeError,IndexError,ArithmeticError)as exc:return _defer(str(exc))


def parse_assessment(text):
    value=json.loads(text,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Non-finite JSON')))
    if (not isinstance(value,dict)or set(value)!={'effect','reason'}or value['effect']not in ('sufficient','incomplete','unknown')
        or not isinstance(value['reason'],str)or not value['reason'].strip()):
        raise ValueError('Exactly effect=sufficient/incomplete/unknown and nonempty reason required')
    return value


def bind_assessment(proposal,text,current_state):
    """No action: bind a strict review to this immutable proposal/source only."""
    try:
        assessment=parse_assessment(text)
        payload={k:v for k,v in proposal.items()if k!='proposal_sha256'}
        if proposal.get('proposal_sha256')!=digest(payload):return _defer('Proposal changed after review preparation')
        if proposal['source_state_sha256']!=digest(public(current_state)):return _defer('Actual review source changed')
        if assessment['effect']!='sufficient':return _defer('B effect assessment: '+assessment['effect']+'; '+assessment['reason'])
        if proposal['decision']=='review_only':
            return {'decision':'review_for_same_A','actions':0,'source_step':current_state['step'],
                    'assessment':assessment,'original_goal_converged':False,'whole_task_success_certified':False,
                    'reason':'No original suffix exists; do not invent actions or finish the task on B authority.'}
        if proposal['decision']!='prepared':return _defer('No supported effect proposal')
        selected=deepcopy(proposal);selected['decision']='selected_experimental_child';selected['requires_effect_review']=False
        proof=selected['stage']['child_recovery'];proof.update(requires_effect_review=False,effect_status='B_assesses_sufficient',
            effect_assessment=assessment,selected_proposal_sha256=proposal['proposal_sha256'])
        proof['frozen_child_contract_sha256']=digest(child_contract(selected['stage']))
        selected['stage_sha256']=digest(selected['stage'])
        selected['selected_child_sha256']=digest(selected);return selected
    except (KeyError,ValueError,TypeError)as exc:return _defer(str(exc))


class EffectFollowthroughProvider:
    """One-use gate; normal compiler owns every original action and future EEF binding."""
    def __init__(self,executor,selected,source):
        if selected.get('decision')!='selected_experimental_child' or selected.get('requires_effect_review')is not False:
            raise ValueError('An unreviewed proposal cannot compile or dispatch its suffix')
        if selected.get('selected_child_sha256')!=digest({k:v for k,v in selected.items()if k!='selected_child_sha256'}):
            raise ValueError('Selected effect child changed')
        stage=selected['stage'];proof=stage['child_recovery']
        if (proof.get('effect_status')!='B_assesses_sufficient' or proof.get('original_goal_converged')is not False
            or proof.get('requires_actual_new_target_convergence_before_suffix')is not False
            or proof.get('internal_indices')!=[] or proof.get('acceptance_physical_steps')!=0
            or selected.get('source_state_sha256')!=digest(public(source))
            or stage['source_step']!=source['step']
            or motion_source(executor.robot.state())!=motion_source(source)):
            raise ValueError('Effect review or actual entrance is unavailable')
        self.executor=executor;self.source=motion_source(source);self.next_index=0
        self.contract_sha256=digest(child_contract(stage))

    def prepare(self,stage,index,description,folder):
        if index!=self.next_index or not 0<=index<len(stage['plan']['steps']):
            raise ValueError('Effect suffix must be consumed once, in original order')
        if digest(child_contract(stage))!=self.contract_sha256:
            raise ValueError('Sealed effect suffix changed')
        actual=motion_source(self.executor.robot.state())
        if description['source_step']!=actual['step'] or (index==0 and actual!=self.source):
            raise ValueError('Effect suffix entrance changed')
        rows=stage.get('execution_receipts',[])
        if len(rows)!=index or any(r.get('completed')is not True or r.get('recovery_failure')
            or r.get('episode_ended') or r.get('result',{}).get('episode_ended')
            or (r.get('primitive')in MOTION and r.get('result',{}).get('converged')is not True) for r in rows):
            raise ValueError('An earlier suffix action did not complete')
        self.next_index+=1
        # No IK call, no move and no fake output. run_step now compiles the
        # unchanged original gripper/withdrawal action at its ACTUAL entrance.
        return None


def execute_selected_followthrough(hub,grounder,artifacts,selected,batch):
    """Explicit experimental callback bridge; never called by formal defaults.

    Caller supplies an already source-bound assessment. This records a distinct
    child receipt, executes ONLY the original suffix via the normal executor,
    and never restores a canceled asynchronous draft or claims task success.
    """
    from sketchik.task_execution import execute_sketch
    from direct_recovery import remember_child_motion_failure
    if getattr(grounder,'experimental_step_provider',None)is not None:
        raise ValueError('Another experimental provider is installed')
    provider=EffectFollowthroughProvider(hub.executor,selected,
        selected['stage']['child_recovery']['actual_source_state'])
    token=selected['selected_child_sha256']
    consumed=getattr(grounder,'experimental_effect_consumed',set())
    if token in consumed:raise ValueError('Effect assessment already consumed')
    plan=selected['plan'];stage=selected['stage'];proof=stage['child_recovery']
    origin={'kind':'experimental_local_recovery','mode':'effect_followthrough',
            'parent_batch':batch-1,'parent_receipt_sha256':selected['parent_receipt_sha256'],
            'effect_assessment':deepcopy(proof['effect_assessment']),
            'selected_child_sha256':token,'original_goal_converged':False}
    artifacts.begin_execution(plan,stage,batch,submission=plan,bound_submission=plan,program_origin=origin)
    grounder.experimental_effect_consumed={*consumed,token}
    grounder.experimental_step_provider=provider
    try:
        receipt=execute_sketch(hub,grounder,plan,batch-1,frozen_binding=stage)
    except BaseException as exc:
        artifacts.interrupt_execution(exc)
        raise
    finally:
        del grounder.experimental_step_provider
    receipt['effect_followthrough']={**origin,'semantic_status':'B_effect_accepted',
        'acceptance_move_inserted':False,'acceptance_physical_steps':0,
        'whole_task_success_certified':False,
        'retained_suffix_completed':receipt.get('commands_completed')is True}
    artifacts.finish_execution(receipt)
    remember_child_motion_failure(hub,receipt)
    return {'receipt':receipt,'stage':stage,'plan':plan}


def review_request(proposal,plan,images,task):
    """Compact question about future authored events, not an already done release."""
    later=deepcopy(plan['steps'][proposal['current_semantic_step_index']+1:])
    context={'assessment_scope':'permission_for_exact_original_suffix','original_task':task,
        'original_current_action':deepcopy(proposal.get('original_current_action')),
        'original_hard_constraints':deepcopy(plan.get('hard_constraints',[])),
        'original_later_semantic_actions':later,'source_step':proposal.get('source_step'),
        'old_goal_reached':False,'effect_program_certified':False}
    current=proposal.get('original_current_action')or{}
    events='\n'.join(f"{i+1}. {x['primitive']} {x.get('command','')} target={x.get('target_id')}: {x.get('intent','')}"for i,x in enumerate(later))or'No original suffix: information for A only.'
    opening=bool(later)and(later[0]['primitive']=='release' or
        (later[0]['primitive']=='set_gripper'and later[0].get('command')=='open'))
    local_question=('May the current motion end HERE so the EXACT original next events can proceed?'if later
        else'May the current motion end HERE with its own CURRENT ACTION intent sufficiently achieved? There are no original later actions to invent or execute.')
    placement=('The next event is OPEN, so the object should still be held NOW. Do not reject merely because it has not yet been released. '
        'Assess whether releasing HERE and taking the original exit would preserve the current placement intent. '
        'Do not invent a support-touch or release-height rule. 'if opening else'')
    prompt=(
        local_question+' This reviews only the CURRENT action and specified suffix. '
        'Do not re-evaluate earlier subtask effects or require evidence for unrelated earlier objects. The high-level A still decides full task success.\n'
        f"Current action: {current.get('intent','')}; target={current.get('target_id')}\n"
        f"Exact original next events, in order:\n{events}\n"
        +placement+
        'The old numeric target was not reached; this is not proof that the current action effect is insufficient. '
        'Not seeing a relevant object is missing evidence, not proof that it is outside the destination. '
        'Use sufficient only when current evidence supports ending THIS action and the exact continuation, incomplete when it contradicts them, and unknown when relevant evidence cannot be determined. '
        'Do not certify full task success or change the next events.\n'
        f"Background full task, not what you are certifying: {task}\n"
        f"Original explicit constraints: {json.dumps(context['original_hard_constraints'],ensure_ascii=False)}\n"
        'Answer with a JSON object containing ONLY effect and reason. effect must be sufficient, incomplete, or unknown; reason is one short explanation about this CURRENT action. Do not repeat this input.')
    return {'prompt':prompt,'review_context':context,'images':deepcopy(images),
            'max_input_tokens':11000,'max_new_tokens':256,'seed':139}
