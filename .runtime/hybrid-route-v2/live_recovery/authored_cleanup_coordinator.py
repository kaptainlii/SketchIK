"""Opt-in execution of an original A-authored failure-cleanup suffix.

No terminal acceptance: the failed interaction remains unresolved. B only has a
semantic veto over the complete, independently authorized original suffix.
"""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import time

from authored_cleanup import (authorize_failure_cleanup,
    validate_failure_cleanup_authorization, build_authored_cleanup_stage)
from authored_cleanup_review import request, selected
from failure_packet import failure_context
from local_choice import LocalChoice, write
from sketchik.motion_record import source_state, record_digest
from sketchik.task_execution import execute_sketch, previous_stage_outcome


class AuthoredCleanupCoordinator:
    def __init__(self, *, worker=None, choose=None, **options):
        self.choose = choose if choose is not None else LocalChoice(worker)

    def __call__(self, *, hub, grounder, artifacts, parent_plan, parent_stage,
                 parent_receipt, batch):
        if hub.robot.done:
            return None
        began=time.perf_counter(); pid=os.getpid()
        state=source_state(hub.robot.state())
        out=hub.run/'experimental_local_recovery'/f'parent_{batch-1:03d}_step_{state["step"]}'
        out.mkdir(parents=True,exist_ok=False)
        attempted=False; review_requests=0
        def accounting():
            return dict(review_requests=review_requests,generation_attempted=attempted,
                model_calls=1 if attempted is True else 0 if attempted is False else 'unknown')
        def defer(reason):
            write(out/'defer.json',dict(reason=reason,**accounting(),physical_steps=0,
                mode='authored_failure_cleanup_R0',original_parent_goal_reached=False,
                fallback='same high-level A'))
            return None
        try:
            if getattr(grounder,'experimental_step_provider',None) is not None:
                return defer('Another experimental provider is installed')
            records=artifacts.ledger.get('batches',[])
            record=deepcopy(records[-1]) if records else None
            ledger_hash=record_digest(record)
            args=(parent_plan,parent_stage,parent_receipt,state,record)
            options=dict(expected_batch=batch-1,expected_ledger_sha256=ledger_hash)
            authorization=authorize_failure_cleanup(*args,**options)
            write(out/'authorization-before-choice.json',authorization)
            if authorization['decision']!='authorized':
                return defer(authorization['reason'])
            context=failure_context(parent_plan,parent_stage,parent_receipt,state,grounder.handoff)
            metadata=dict(source_step=state['step'],source_state_sha256=record_digest(state),
                original_goal=context['last_dispatched_absolute_goal'],
                candidate_manifest_sha256=record_digest(authorization))
            child=build_authored_cleanup_stage(*args,metadata,**options)
            write(out/'child-before-choice.json',child)
            if child['decision']!='prepared':
                return defer(child['reason'])
            req=request(authorization,context)
            write(out/'context.json',context)
            write(out/'parent-failure.json',parent_receipt)
            write(out/'request-before-choice.json',req)
            seals=dict(pid=pid,source_state=state,parent_ledger_sha256=ledger_hash,
                parent_plan_sha256=record_digest(parent_plan),parent_stage_sha256=record_digest(parent_stage),
                parent_receipt_sha256=record_digest(parent_receipt),child_sha256=record_digest(child),
                authorization_sha256=record_digest(authorization),request_sha256=record_digest(req),
                files={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in out.rglob('*') if p.is_file()})
            write(out/'pre-choice-seal.json',seals)
        except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:
            return defer('Original cleanup unavailable: '+str(exc))
        try:
            review_requests=1;attempted='unknown'
            choice=self.choose(req,out/'model',['R0'])
            flag=choice.get('generation_attempted') if isinstance(choice,dict) else None
            attempted=flag if type(flag) is bool else 'unknown'
            write(out/'model-choice.json',choice)
            if not selected(choice):
                return defer(choice['reason'])
            if (os.getpid()!=pid or hub.robot.done or source_state(hub.robot.state())!=state
                or record_digest(artifacts.ledger['batches'][-1])!=ledger_hash
                or record_digest(parent_plan)!=seals['parent_plan_sha256']
                or record_digest(parent_stage)!=seals['parent_stage_sha256']
                or record_digest(parent_receipt)!=seals['parent_receipt_sha256']
                or record_digest(child)!=seals['child_sha256']
                or record_digest(authorization)!=seals['authorization_sha256']
                or record_digest(req)!=seals['request_sha256']):
                raise ValueError('Authored cleanup source/parent/ledger/child changed')
            rechecked=validate_failure_cleanup_authorization(authorization['authorization'],*args,**options)
            if rechecked.get('decision')!='authorized':
                raise ValueError('Original A authorization no longer valid: '+str(rechecked.get('reason')))
            if getattr(grounder,'experimental_step_provider',None) is not None:
                raise ValueError('Another experimental provider was installed while reviewing')
            if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in seals['files'].items()):
                raise ValueError('Sealed cleanup evidence changed')
        except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:
            return defer('Cleanup veto or boundary rejection: '+str(exc))
        origin=dict(kind='experimental_local_recovery',mode='authored_failure_cleanup_R0',
            parent_batch=batch-1,parent_receipt_sha256=seals['parent_receipt_sha256'],
            candidate_id='R0',child_before_choice_sha256=seals['child_sha256'],
            original_A_authorization_sha256=seals['authorization_sha256'],
            model_request_sha256=seals['request_sha256'])
        artifacts.begin_execution(child['plan'],child['stage'],batch,submission=child['plan'],
            bound_submission=child['plan'],program_origin=origin)
        try:
            receipt=execute_sketch(hub,grounder,child['plan'],batch-1,frozen_binding=child['stage'])
        except BaseException as exc:
            artifacts.interrupt_execution(exc)
            write(out/'interrupted.json',dict(error=f'{type(exc).__name__}: {exc}',
                actual_stop=source_state(hub.robot.state()),parent_failure_unchanged=True))
            raise
        receipt['authored_failure_cleanup']=dict(candidate_id='R0',
            parent_receipt_sha256=seals['parent_receipt_sha256'],original_parent_goal_reached=False,
            original_effect_status='unresolved',whole_task_success_certified=False,
            model_role='authored purpose veto only; no physical certification')
        artifacts.finish_execution(receipt)
        from sketchik.linear_push import motion_failed
        for item in receipt.get('steps',[]):
            result=item.get('result') or {}
            if type(result.get('actions')) is int and result['actions']>0 and result.get('converged') is False and motion_failed(result):
                goal=result.get('continuation_goal') or item.get('parameters',{})
                if 'position' in goal and 'quaternion_xyzw' in goal:
                    hub.single_last_motion_failure=deepcopy(dict(failure_stage='motion',executed=True,
                        actual_motion=result,original_absolute_goal=goal))
        if not receipt.get('commands_completed'):
            hub.episode_state.remember_route_failure(previous_stage_outcome(receipt))
        write(out/'receipt.json',receipt)
        write(out/'summary.json',dict(mode='authored_failure_cleanup_R0',**accounting(),
            source_step=state['step'],final_step=hub.robot.steps,
            new_physical_steps=hub.robot.steps-state['step'],commands_completed=receipt.get('commands_completed'),
            original_parent_goal_reached=False,original_effect_status='unresolved',
            original_parent_receipt_unchanged=record_digest(parent_receipt)==seals['parent_receipt_sha256'],
            whole_task_success_certified=False,program_candidate_search=False,
            generation_s=choice.get('generation_s'),wall_s=time.perf_counter()-began))
        hub.emit(dict(event='experimental_local_recovery_finished',**origin,
            source_step=hub.robot.steps,commands_completed=receipt.get('commands_completed')))
        return dict(receipt=receipt,stage=child['stage'],plan=child['plan'])
