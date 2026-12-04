"""Opt-in current-interaction C0 review; no numerical proposal pool or provider.

The ordinary T1 path owns its same-target bounded recovery before this callback.
A selected C0 only dispatches the already-sealed original undispatched suffix.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

from failure_packet import failure_context
from local_choice import LocalChoice, write
from terminal_child import build_terminal_child_stage
from sketchik.motion_record import source_state, record_digest
from sketchik.task_execution import execute_sketch, previous_stage_outcome


INSTRUCTIONS = 'Review only the CURRENT failed interaction and whether the original remaining actions can proceed from the actual stopped pose. This is not a whole-task completion review. Judge the exact current subtask/intent and the two CURRENT STOP images below. Completed preceding actions stay completed; do not require re-demonstrating unrelated earlier subtasks. No prior intended physical effect is automatically certified. If the current intended interaction is not sufficient or the needed evidence is unclear, defer. You cannot change actions, choose a new pose or certify task success.\nReturn only {"decision":"select","candidate_id":"C0","reason":"one short current-interaction reason"} or {"decision":"defer","reason":"one short current-interaction uncertainty"}.\n'



PLANNER_DECLARATION_FIELDS = ('visible_evidence', 'intent', 'preconditions',
                              'held_object_id', 'held_pose_relation')


def _ledger_tail(artifacts):
    ledger = getattr(artifacts, 'ledger', None)
    batches = ledger.get('batches') if isinstance(ledger, dict) else None
    return batches[-1] if isinstance(batches, list) and batches else None


def parent_planner_context(artifacts, parent_batch, parent_receipt):
    """Read only the accepted current parent's original submission declarations.

    Values stay verbatim. A program/bound submission is never relabeled as a
    model submission or as a new observation. Provenance hashes remain private.
    """
    record = _ledger_tail(artifacts)
    payload = dict(source='unknown',
        scope='Original planner explanations, claims and preconditions, preserved verbatim; '
              'not new measured evidence or certification. Source names the actual submission field, '
              'and program/bound text is not attributed to the model.',
        fields={key:'unknown' for key in PLANNER_DECLARATION_FIELDS})
    provenance = dict(parent_batch=parent_batch,
        parent_receipt_sha256=record_digest(parent_receipt),
        ledger_tail_sha256=record_digest(record), source='unknown', status='unavailable')
    if (not isinstance(record, dict) or record.get('batch')!=parent_batch
            or record.get('status')!='finished'
            or record_digest(record.get('receipt'))!=provenance['parent_receipt_sha256']):
        return payload, provenance
    provenance.update(status='matched_accepted_parent', ledger_batch=record['batch'])
    for source in ('model_submission', 'program_submission', 'request_bound_submission'):
        submission = record.get(source)
        if isinstance(submission, dict):
            payload['source'] = source
            payload['fields'] = {key:deepcopy(submission[key]) if key in submission else 'unknown'
                                 for key in PLANNER_DECLARATION_FIELDS}
            provenance.update(source=source, submission_sha256=record_digest(submission))
            break
    return payload, provenance


def focused_context(context, child):
    """Explicit field allowlist: no global task, object catalog or cloud dump."""
    fields = ('original_subtask', 'unfinished_parent_step', 'original_constraints',
              'complete_original_steps', 'actual_stop')
    result = {key: deepcopy(context[key]) for key in fields}
    actual = context['actual_robot_state']
    result['current_measured_hand'] = {key: deepcopy(actual[key]) for key in
        ('step', 'position', 'quaternion_xyzw', 'gripper_command')}
    result['review_candidate'] = dict(candidate_id='C0',
        meaning='Accept this actual stopped pose as sufficient for the CURRENT original intended interaction, then execute exactly the original undispatched suffix. Do not repeat any completed move. The original numeric goal remains NOT reached. No replacement motion is proposed.',
        original_remaining_actions=deepcopy(child['plan']['steps']))
    return result


def request(context, images):
    return dict(prompt=INSTRUCTIONS+json.dumps(context, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False), images=deepcopy(images),
        max_new_tokens=160, max_input_tokens=11000, seed=139,
        reply_contract='focused_terminal_id_only_v1')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_images(stopped, state, folder):
    """Transmit dual native resolution JPEG95; preserve original PNG/depth/K/W."""
    from PIL import Image, __version__ as pillow_version
    folder = Path(folder); folder.mkdir(exist_ok=False)
    images, conversions = [], []
    for camera in ('agentview', 'robot0_eye_in_hand'):
        original = Path(stopped['fixture'])/'source-native'/f'{camera}.png'
        target = folder/f'{camera}.jpg'
        with Image.open(original) as image:
            size = image.size
            image.convert('RGB').save(target, format='JPEG', quality=95, subsampling=0, optimize=True)
        with Image.open(target) as image:
            if image.size != size:
                raise ValueError('Native image dimensions changed')
        images.append(dict(label=f'CURRENT STOP after failed move, {camera}, step {state["step"]}',
                           path=str(target.resolve())))
        conversions.append(dict(camera=camera, source_png=str(original.resolve()),
            source_png_sha256=_sha(original), jpeg=str(target.resolve()), jpeg_sha256=_sha(target),
            native_size=list(size), quality=95, subsampling=0, optimize=True, resized=False,
            pillow_version=pillow_version))
    evidence = dict(source_step=state['step'], observation_id=stopped['observation_id'],
        image_sha256={item['path']:_sha(item['path']) for item in images},
        native_dual_RGBD_fixture=stopped['fixture'], conversions=conversions)
    write(folder/'evidence.json', evidence)
    return evidence, images


def _selected(choice):
    # The choice adapters add transport accounting, never semantic edits.
    metadata = {'input_tokens', 'generation_s', 'generation_attempted', 'request_sha256',
                'worker_job', 'bridge_job_id'}
    if not isinstance(choice, dict) or choice.get('decision') not in ('select', 'defer'):
        raise ValueError('Expected ID-only select/defer')
    fields = {'decision', 'reason', 'candidate_id'} if choice['decision']=='select' else {'decision', 'reason'}
    if set(choice)-metadata != fields or not isinstance(choice.get('reason'), str) or not choice['reason'].strip():
        raise ValueError('Invalid ID-only review fields/reason')
    if choice['decision']=='select' and choice['candidate_id']!='C0':
        raise ValueError('Only the presealed C0 may be selected')
    return choice['decision']=='select'


class FocusedTerminalCoordinator:
    def __init__(self, *, worker=None, choose=None, **options):
        # Legacy wrapper options (profile/audit/include_terminal) do not invoke
        # any candidate audit/search in this backend.
        self.choose = choose if choose is not None else LocalChoice(worker)

    def __call__(self, *, hub, grounder, artifacts, parent_plan, parent_stage, parent_receipt, batch):
        choice=getattr(self,'native_choice',self.choose)
        if hasattr(choice,'bind_robot'):choice.bind_robot(hub)
        if hub.robot.done:
            return None
        from coordinator import snapshot
        began = time.perf_counter()
        pid = os.getpid()
        state = source_state(hub.robot.state())
        out = hub.run/'experimental_local_recovery'/f'parent_{batch-1:03d}_step_{state["step"]}'
        out.mkdir(parents=True, exist_ok=False)

        def accounting(review_requests, generation_attempted):
            calls = 1 if generation_attempted is True else 0 if generation_attempted is False else 'unknown'
            return dict(review_requests=review_requests, generation_attempted=generation_attempted, model_calls=calls)

        def defer(reason, review_requests=0, generation_attempted=False):
            write(out/'defer.json', dict(reason=reason, **accounting(review_requests, generation_attempted), physical_steps=0,
                fallback='T3 same high-level A', original_numeric_goal_reached=False))
            return None

        if getattr(grounder, 'experimental_step_provider', None) is not None:
            return defer('Another experimental step provider is installed')
        try:
            context = failure_context(parent_plan, parent_stage, parent_receipt, state, grounder.handoff)
            metadata = dict(source_step=state['step'], source_state_sha256=record_digest(state),
                original_goal=context['last_dispatched_absolute_goal'],
                candidate_manifest_sha256=record_digest(dict(kind='focused_terminal_C0',
                    parent_receipt_sha256=context['parent_receipt_sha256'], source_state=state)))
            # Eligibility before observation/model; no ineligible case calls B.
            eligible = build_terminal_child_stage(parent_plan, parent_stage, parent_receipt, state, metadata)
            write(out/'terminal-eligibility.json', eligible)
            if eligible['decision']!='prepared':
                return defer(eligible['reason'])
            stopped = snapshot(hub, state, out/'stopped')
            metadata.update(observation_id=stopped['observation_id'], observation_source_step=state['step'])
            child = build_terminal_child_stage(parent_plan, parent_stage, parent_receipt, state, metadata)
            if child['decision']!='prepared':
                return defer(child['reason'])
            planner, planner_provenance = parent_planner_context(artifacts, batch-1, parent_receipt)
            write(out/'parent-planner-provenance.json', planner_provenance)
            write(out/'context.json', context)  # Full local proof for FileChoice's state boundary only.
            write(out/'parent-failure.json', parent_receipt)
            write(out/'terminal-child-before-choice.json', child)
            _, images = current_images(stopped, state, out/'current-images')
            focused = focused_context(context, child)
            focused['original_planner_declarations'] = planner
            write(out/'focused-context.json', focused)
            req = request(focused, images)
            write(out/'focused-request.json', req)
            seals = dict(pid=pid, source_state=state,
                parent_planner_provenance=planner_provenance,
                parent_plan_sha256=record_digest(parent_plan), parent_stage_sha256=record_digest(parent_stage),
                parent_receipt_sha256=record_digest(parent_receipt), child_sha256=record_digest(child),
                request_sha256=record_digest(req),
                file_sha256={str(path.resolve()):_sha(path) for path in out.rglob('*') if path.is_file()})
            write(out/'pre-choice-seal.json', seals)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return defer('Focused C0 input unavailable: '+str(exc))
        generation_attempted = 'unknown'
        try:
            choice = self.choose(req, out/'model', ['C0'])
            flag = choice.get('generation_attempted') if isinstance(choice, dict) else None
            generation_attempted = flag if type(flag) is bool else 'unknown'
            write(out/'model-choice.json', choice)
            if not _selected(choice):
                return defer(choice['reason'], review_requests=1, generation_attempted=generation_attempted)
            if (os.getpid()!=pid or hub.robot.done or source_state(hub.robot.state())!=state
                    or record_digest(_ledger_tail(artifacts))!=planner_provenance['ledger_tail_sha256']
                    or record_digest(parent_plan)!=seals['parent_plan_sha256']
                    or record_digest(parent_stage)!=seals['parent_stage_sha256']
                    or record_digest(parent_receipt)!=seals['parent_receipt_sha256']
                    or record_digest(child)!=seals['child_sha256']
                    or record_digest(child['stage'])!=child['stage_sha256']
                    or record_digest(child['plan'])!=child['plan_sha256']
                    or record_digest(req)!=seals['request_sha256']):
                raise ValueError('Focused C0 PID/source/parent/child/request/planner-record boundary changed')
            if any(_sha(path)!=digest for path, digest in seals['file_sha256'].items()):
                raise ValueError('Focused C0 sealed image/native/proof file changed')
            if getattr(grounder, 'experimental_step_provider', None) is not None:
                raise ValueError('Another experimental step provider is installed')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return defer('Focused C0 rejected: '+str(exc), review_requests=1, generation_attempted=generation_attempted)
        origin = dict(kind='experimental_local_recovery', mode='focused_terminal_C0', parent_batch=batch-1,
            parent_receipt_sha256=seals['parent_receipt_sha256'], candidate_id='C0',
            child_before_choice_sha256=seals['child_sha256'], model_request_sha256=seals['request_sha256'])
        artifacts.begin_execution(child['plan'], child['stage'], batch, submission=child['plan'],
            bound_submission=child['plan'], program_origin=origin)
        # No provider and no extra motion. The ordinary executor binds future
        # relative EEF expressions, conditions and contact/gripper effects.
        try:
            receipt = execute_sketch(hub, grounder, child['plan'], batch-1, frozen_binding=child['stage'])
        except BaseException as exc:
            artifacts.interrupt_execution(exc)
            write(out/'interrupted.json', dict(error=f'{type(exc).__name__}: {exc}',
                actual_stop=source_state(hub.robot.state()), parent_failure_unchanged=True))
            raise
        # This annotation is carried back to the same A with the standard
        # child receipt. It never edits the original failed parent receipt.
        receipt['focused_terminal_recovery'] = dict(candidate_id='C0',
            parent_receipt_sha256=seals['parent_receipt_sha256'],
            original_numeric_goal_reached=False, semantic_status='model_proposal_only',
            whole_task_success_certified=False, contact_or_grasp_certified=False)
        artifacts.finish_execution(receipt)
        # Keep T3's stagnant-goal guard on the last actually sent failed child
        # goal, rather than the earlier parent or a zero-action rejection.
        from sketchik.linear_push import motion_failed
        for item in receipt.get('steps', []):
            result = item.get('result') or {}
            if (type(result.get('actions')) is int and result['actions'] > 0
                    and result.get('converged') is False and motion_failed(result)):
                goal = result.get('continuation_goal') or item.get('parameters', {})
                if 'position' in goal and 'quaternion_xyzw' in goal:
                    hub.single_last_motion_failure = deepcopy(dict(failure_stage='motion', executed=True,
                        actual_motion=result, original_absolute_goal=goal))
        if not receipt.get('commands_completed'):
            hub.episode_state.remember_route_failure(previous_stage_outcome(receipt))
        write(out/'receipt.json', receipt)
        write(out/'summary.json', dict(mode='focused_terminal_C0', **accounting(1, generation_attempted),
            source_step=state['step'], final_step=hub.robot.steps,
            new_physical_steps=hub.robot.steps-state['step'], commands_completed=receipt.get('commands_completed'),
            original_parent_goal_reached=False, original_numeric_goal_reached=False,
            original_parent_receipt_unchanged=record_digest(parent_receipt)==seals['parent_receipt_sha256'],
            semantic_status='model_proposal_only', whole_task_success_certified=False,
            contact_or_grasp_certified=False, program_candidate_search=False,
            fallback_on_failure='T3 same high-level A', generation_s=choice.get('generation_s'),
            wall_s=time.perf_counter()-began))
        hub.emit(dict(event='experimental_local_recovery_finished', **origin,
            source_step=hub.robot.steps, commands_completed=receipt.get('commands_completed')))
        return dict(receipt=receipt, stage=child['stage'], plan=child['plan'])
