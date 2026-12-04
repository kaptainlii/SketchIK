"""Explicit direct-B experiment for a bound, zero-dispatch IK rejection only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from compile_failure import (compile_failure_context, load_execution_observation,
                             validate_compile_boundary)
from failure_packet import current_reference_context
from local_choice import write
from sketchik.motion_record import record_digest, source_state
from sketchik.task_execution import execute_sketch, previous_stage_outcome


INSTRUCTIONS = '''You are the Tier-2 direct motion-revision model for a zero-dispatch IK compilation rejection.
The original move was bound to the complete absolute target below, but its IK endpoint/path compilation failed BEFORE dispatch. There is no motion result for this point. Do not call the rejected target the last dispatched target, claim a physical collision or infer task success. The separately recorded previous completed target is historical only. Read tier1.status literally: missing evidence is NOT a claim that a same-target Tier-1 numerical attempt happened or failed. This adapter makes no additional T1 attempt.
Directly revise the remaining MOVE point poses and optionally add up to THREE approach waypoints total. Preserve the original object, destination, grasp/contact purpose, constraints and later task. Do not replay completed actions or change/add/remove gripper events, waits, rotations or their order. If no useful correction is supported, defer. You are NOT choosing from program-generated routes. A numerical solution does not establish contact safety, holding or task success.
For the REJECTED index only, offset_delta_m is a WORLD XYZ change in METRES from undispatched_absolute_goal, NOT from the actual EEF and NOT from a previous dispatched target. Each via uses the same original undispatched target as its base. orientation='preserve' keeps that target's full orientation.
For later original MOVE points, offset_delta_m adds to their original offset_m in the original offset_frame. Preserve the original anchor and reference. Relative EEF suffix points bind only at their actual future entrances; do not calculate their absolute coordinates now. orientation='preserve' retains the original expression.
WORLD +Z is up. Explicit orientation is a complete WORLD vector pair: finger_direction points from palm along fingers and closing_axis points across fingers. They must be nonzero and perpendicular; they are not Euler angles. Current images show the unchanged actual compilation entrance, not motion before/after evidence. A same rejected goal with no changed approach, or a current-pose placeholder before that same goal, is not a correction.
Return JSON only: {"decision":"defer","reason":"why"} or {"decision":"revise","reason":"what changed and original intent preserved","edits":[{"original_expanded_index":REJECTED_INDEX,"offset_delta_m":[0,0,0],"orientation":"preserve","via":[]}]}. The zeros are schema placeholders; choose from current evidence. Include the rejected index; optional other edits may target later MOVE indices. Each via contains only offset_delta_m and orientation. Do not provide tools, candidate IDs, joint angles or absolute XYZ in offset_delta_m.
'''


def request(context, images):
    # Keep the complete proof in context.json for the program's later recheck.
    # Its failure, T1, state and goal are already present at the top level; the
    # model does not need a second copy of these numerical records.
    public_context = deepcopy(context)
    proof = public_context.pop('compile_boundary_proof')
    public_context['program_boundary_proof_sha256'] = record_digest(proof)
    return {'prompt': INSTRUCTIONS + '\n' + json.dumps(public_context, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False), 'images': deepcopy(images),
        'max_new_tokens': 512, 'max_input_tokens': 11000, 'seed': 139,
        'reply_contract': 'direct_move_revision_v1'}


def current_images(state, fixture, out):
    """Only real current entrance images; do not fabricate a before/stop pair."""
    out = Path(out)
    out.mkdir(exist_ok=False)
    images = []
    for camera in ('agentview', 'robot0_eye_in_hand'):
        path = Path(fixture) / 'source-native' / (camera + '.png')
        if not path.is_file():
            raise ValueError('Current native compile entrance image is unavailable')
        images.append({'label': f'CURRENT unchanged zero-dispatch compile entrance, {camera}, step {state["step"]}',
                       'path': str(path.resolve())})
    evidence = {'source_step': state['step'], 'before_motion_evidence': 'not_applicable_no_dispatch',
        'image_sha256': {row['path']: hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() for row in images},
        'scope': 'Current original-entry observations only; no target movement/contact/task success inferred'}
    write(out / 'evidence.json', evidence)
    return evidence, images


def run(coordinator, *, hub, grounder, artifacts, parent_plan, parent_stage, parent_receipt, batch):
    from coordinator import snapshot
    from direct_child import build_direct_compile_child
    from direct_recovery import DirectPoseProvider, remember_child_motion_failure

    if hub.robot.done or not coordinator.allow_compile_failures:
        return None
    began = time.perf_counter()
    state = source_state(hub.robot.state())
    out = hub.run / 'experimental_local_recovery' / f'parent_{batch-1:03d}_step_{state["step"]}_compile'
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'original-zero-dispatch-receipt.json', parent_receipt)
    original_hashes = [record_digest(value) for value in (parent_plan, parent_stage, parent_receipt)]
    try:
        observation = load_execution_observation(hub.run, parent_receipt)
        context = compile_failure_context(parent_plan, parent_stage, parent_receipt,
                                          state, grounder.handoff, observation)
    except (OSError, KeyError, ValueError, TypeError, IndexError) as error:
        write(out / 'defer.json', {'reason': str(error), 'model_calls': 0, 'physical_steps': 0})
        return None
    proof = context['compile_boundary_proof']
    write(out / 'zero-dispatch-boundary-proof.json', proof)
    try:
        saved = snapshot(hub, state, out / 'unchanged-entrance')
        visual, images = current_images(state, saved['fixture'], out / 'current-evidence')
    except (OSError, ValueError) as error:
        write(out / 'defer.json', {'reason': str(error), 'model_calls': 0, 'physical_steps': 0})
        return None
    context.update(current_evidence=visual,
        current_reference_geometry=current_reference_context(getattr(artifacts, 'latest', None), state),
        recovery_chain=['Original bound zero-dispatch IK rejection',
            'T1 status as explicitly recorded, not presumed', 'T2 direct B move revision', 'Same high-level A on child failure'])
    write(out / 'context.json', context)
    response = coordinator.choose(request(context, images), out / 'model', [])
    write(out / 'model-choice.json', response)
    if response['decision'] != 'revise':
        return None
    if ([record_digest(value) for value in (parent_plan, parent_stage, parent_receipt)] != original_hashes
            or source_state(hub.robot.state()) != state
            or any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
                   for path, expected in visual['image_sha256'].items())):
        raise ValueError('Direct compile revision entrance or immutable parent changed')
    fresh_observation = load_execution_observation(hub.run, parent_receipt)
    fresh_proof = validate_compile_boundary(parent_plan, parent_stage, parent_receipt, state, fresh_observation)
    if fresh_proof != proof:
        raise ValueError('Original zero-dispatch proof/observation changed during B request')
    revision = {key: deepcopy(response[key]) for key in ('decision', 'reason', 'edits')}
    metadata = {'source_step': state['step'], 'source_state_sha256': record_digest(state),
        'original_goal': proof['undispatched_absolute_goal'], 'observation_id': saved['observation_id'],
        'observation_source_step': state['step'], 'candidate_manifest_sha256': record_digest(revision)}
    child = build_direct_compile_child(parent_plan, parent_stage, parent_receipt,
        state, metadata, revision, fresh_observation)
    write(out / 'independent-child-before-dispatch.json', child)
    if child['decision'] != 'prepared':
        write(out / 'defer.json', {'reason': child['reason'], 'model_calls': 1, 'physical_steps': 0})
        return None
    if getattr(grounder, 'experimental_step_provider', None) is not None:
        raise ValueError('Another experimental provider is active')
    provider = DirectPoseProvider(hub.executor, child['stage'], state)
    origin = {'kind': 'experimental_local_recovery', 'mode': 'direct_molmo_compile_T2',
        'parent_batch': batch - 1, 'parent_receipt_sha256': proof['parent_receipt_sha256'],
        'compile_boundary_sha256': record_digest(proof), 'revision_sha256': record_digest(revision),
        'child_before_dispatch_sha256': record_digest(child), 'original_target_dispatched': False}
    artifacts.begin_execution(child['plan'], child['stage'], batch, submission=child['plan'],
        bound_submission=child['plan'], program_origin=origin)
    grounder.experimental_step_provider = provider
    try:
        receipt = execute_sketch(hub, grounder, child['plan'], batch - 1, frozen_binding=child['stage'])
    except BaseException as error:
        artifacts.interrupt_execution(error)
        write(out / 'interrupted.json', {'error': f'{type(error).__name__}: {error}',
            'actual_state': source_state(hub.robot.state())})
        raise
    finally:
        del grounder.experimental_step_provider
    artifacts.finish_execution(receipt)
    remember_child_motion_failure(hub, receipt)
    if not receipt.get('commands_completed'):
        hub.episode_state.remember_route_failure(previous_stage_outcome(receipt))
    write(out / 'child-receipt.json', receipt)
    write(out / 'summary.json', {'mode': origin['mode'], 'parent_source_step': state['step'],
        'final_step': hub.robot.steps, 'child_physical_steps': hub.robot.steps - state['step'],
        'original_rejected_point_actions': 0, 'parent_receipt_unchanged': True,
        'tier1_status': proof['tier1']['status'], 'commands_completed': receipt.get('commands_completed'),
        'whole_task_success_certified': False, 'collision_certified': False,
        'wall_s': time.perf_counter() - began, 'fallback_on_failure': 'same high-level A',
        'scope': 'Independent child dispatch only; original rejected point has no motion result'} )
    hub.emit({'event': 'experimental_local_recovery_finished', **origin,
        'source_step': hub.robot.steps, 'commands_completed': receipt.get('commands_completed')})
    return {'receipt': receipt, 'stage': child['stage'], 'plan': child['plan']}
