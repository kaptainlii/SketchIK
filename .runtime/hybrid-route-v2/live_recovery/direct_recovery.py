"""Optional T1 -> direct Molmo move revision -> same high-A recovery experiment."""
from copy import deepcopy
import json
from pathlib import Path
import time

from failure_packet import failure_context, current_reference_context
from goal_pose import check_parent_goal_representations
from local_choice import LocalChoice, write
from temporal_evidence import collect, append_public_hand
from sketchik.motion_record import source_state, record_digest, validate_motion
from sketchik.task_execution import execute_sketch, previous_stage_outcome


INSTRUCTIONS = '''You are the Tier-2 motion recovery model for this robot sketch.
The real move did not converge after the ordinary same-target Tier-1 recovery. This does not prove that IK has no solution or identify a collision cause.
Directly revise the remaining MOVE point poses and, if useful, insert up to THREE approach waypoints in total. You are NOT choosing from program-generated routes. Preserve the original object, destination, grasp/contact purpose and later task. Do not replay completed actions or change/add/remove gripper events, waits, rotations or their order. If no meaningful correction is supported, defer.
The complete original sketch, exact failed index, actual state/target and before/stop images are provided. Choose a useful hand posture, not only a numeric error reduction. For grasping consider the final gripping point and subsequent handling as well as the approach. For contact motion preserve the intended object interaction. Read the original constraints and explain what you preserve. No task success is certified by an IK solution or a model explanation.
WORLD +Z is up. Positions and offsets are METRES. Orientation uses WORLD direction vectors: finger_direction points from the palm along the fingers, closing_axis points across the two fingers. The two vectors must be nonzero and perpendicular. These are NOT Euler angles.
For the FAILED point, offset_delta_m is a WORLD XYZ change from the LAST DISPATCHED ABSOLUTE EEF target, not from the actual stop and not a new absolute position. orientation='preserve' preserves that target orientation. Each optional via uses the same original target as its base.
For a LATER original move point, offset_delta_m adds to its original offset_m in that point's ORIGINAL offset_frame. Keep its original anchor and reference. Relative EEF points will bind only when actually entered; do not precompute their absolute positions. orientation='preserve' retains the original orientation expression. To change it use the WORLD finger/closing vectors above.
BEFORE/STOP images are actual views; the wrist camera moves. EEF travel is not object travel. Observed plane offsets have uncertain part identity and cannot alone establish success. A withdrawal is not completion of an unfinished object interaction.
Return JSON only, either {"decision":"defer","reason":"why"}, or:
{"decision":"revise","reason":"correction and original intent preserved","edits":[{"original_expanded_index":FAILED_INDEX,"offset_delta_m":[0,0,0],"orientation":"preserve","via":[]}]}
Choose the deltas and orientation using this case's evidence; the zeros above are format placeholders. Include the failed index in edits. Additional edits may address later MOVE indices. A via item has only offset_delta_m and orientation. Do not provide tools, candidate IDs, joint angles or absolute XYZ in offset_delta_m.
If the original goal is reported stagnant, do not merely submit that same goal again or prepend the actual stopped pose as a placeholder. Supply a genuinely changed approach or target, or defer.
'''


def decode(text):
    def invalid(value):
        raise ValueError('Non-finite JSON number: '+value)
    reply = json.loads(text, parse_constant=invalid)
    if not isinstance(reply, dict) or reply.get('decision') not in ('revise', 'defer'):
        raise ValueError('Expected a direct revision or defer')
    keys = {'decision', 'reason', 'edits'} if reply['decision']=='revise' else {'decision', 'reason'}
    if set(reply)!=keys or not isinstance(reply['reason'],str) or not reply['reason'].strip():
        raise ValueError('Direct reply fields/reason invalid')
    if reply['decision']=='revise' and (not isinstance(reply['edits'],list) or not reply['edits']):
        raise ValueError('Direct revision requires move edits')
    return reply


def request(context, images):
    return dict(prompt=INSTRUCTIONS+'\n'+json.dumps(context,ensure_ascii=False,separators=(',',':'),allow_nan=False),
                images=deepcopy(images),max_new_tokens=512,max_input_tokens=11000,seed=139,
                reply_contract='direct_move_revision_v1')


def remember_child_motion_failure(hub, receipt):
    """T3 sees the last real child target, never a zero-action compile rejection."""
    from sketchik.linear_push import motion_failed
    for item in receipt.get('steps', []):
        result = item.get('result') or {}
        if (type(result.get('actions')) is int and result['actions'] > 0
                and result.get('converged') is False and motion_failed(result)):
            goal = result.get('continuation_goal') or item.get('parameters', {})
            if 'position' in goal and 'quaternion_xyzw' in goal:
                hub.single_last_motion_failure = deepcopy(dict(failure_stage='motion', executed=True,
                    actual_motion=result, original_absolute_goal=goal))


class DirectPoseProvider:
    def __init__(self, executor, stage, source):
        self.executor=executor
        self.indices=set(stage['child_recovery']['internal_indices'])
        self.stage_hash=record_digest({**stage,'execution_receipts':[]})
        self.source=source_state(source)
        self.seen=set()
        self.failed=False

    def prepare(self,stage,index,description,folder):
        if index not in self.indices:
            if self.failed or self.seen!=self.indices:
                raise ValueError('Original suffix cannot precede completed direct poses')
            return None
        if self.failed or index in self.seen:
            raise ValueError('Direct point already consumed or failed')
        if record_digest({**stage,'execution_receipts':[]})!=self.stage_hash:
            raise ValueError('Sealed direct child changed')
        actual=source_state(self.executor.robot.state())
        if description['source_step']!=actual['step'] or (index==min(self.indices) and actual!=self.source):
            raise ValueError('Direct point entrance changed')
        pose=deepcopy(stage['selections'][index])
        artifact=self.executor.prepare_motion([pose])
        validate_motion(artifact,self.executor.robot.state(),id(self.executor))
        if source_state(self.executor.robot.state())!=actual:
            raise ValueError('Direct compile advanced physical state')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        write(folder/'prepared-native-motion.json',artifact)
        compiled=dict(parameters=pose,compiled_motion=artifact,needs_observation=False,
            checked_route=None,audit=dict(compiled_pose=pose,source_step=actual['step'],
                parameter_source='molmo_direct_revision',collision_checked=False),
            check=dict(ik_pass=True,collision_checked=False),
            parameter_source='molmo_direct_revision',experimental_native_recovery=True,no_generic_T1=True)
        def complete(result,sent,state):
            okay=(result.get('converged')is True and sent==artifact
                  and source_state(state)==source_state(self.executor.robot.state())
                  and source_state(result.get('state',{}))==source_state(state)
                  and not result.get('stop_evidence') and not result.get('episode_ended'))
            if okay:self.seen.add(index)
            else:self.failed=True
            return okay
        return dict(compiled=compiled,complete=complete,stop_condition=None)


class DirectCoordinator:
    def __init__(self,*,worker=None,choose=None,allow_compile_failures=False,**options):
        if type(allow_compile_failures) is not bool:
            raise ValueError('allow_compile_failures must be an explicit boolean')
        self.choose=choose if choose is not None else LocalChoice(worker,decoder=decode)
        self.options=options
        self.allow_compile_failures=allow_compile_failures

    def compile_failure(self, **arguments):
        """Separate opt-in entry; an undispached IK target is not a motion failure."""
        from compile_recovery import run
        return run(self, **arguments)

    def __call__(self,*,hub,grounder,artifacts,parent_plan,parent_stage,parent_receipt,batch):
        if hasattr(self.choose,'bind_robot'):self.choose.bind_robot(hub)
        index=parent_receipt.get('failed_step_index')
        if (self.allow_compile_failures and parent_receipt.get('binding_failure') is not None
                and not any(row.get('expanded_step_index')==index for row in parent_receipt.get('steps',[]))):
            return self.compile_failure(hub=hub,grounder=grounder,artifacts=artifacts,
                parent_plan=parent_plan,parent_stage=parent_stage,parent_receipt=parent_receipt,batch=batch)
        from coordinator import snapshot
        from direct_child import build_direct_child
        if hub.robot.done:return None
        began=time.perf_counter();state=source_state(hub.robot.state())
        out=hub.run/'experimental_local_recovery'/f'parent_{batch-1:03d}_step_{state["step"]}'
        out.mkdir(parents=True,exist_ok=False)
        try:
            context=failure_context(parent_plan,parent_stage,parent_receipt,state,grounder.handoff)
            proof=check_parent_goal_representations(parent_receipt,context['last_dispatched_absolute_goal'])
        except (ValueError,KeyError,TypeError) as exc:
            write(out/'defer.json',dict(reason=str(exc),model_calls=0,physical_steps=0));return None
        write(out/'parent-failure.json',parent_receipt);write(out/'goal-representation-equivalence.json',proof)
        saved=snapshot(hub,state,out/'stopped')
        try:
            temporal,images=collect(hub.run,parent_receipt,state,saved['fixture'],out/'temporal')
            append_public_hand(temporal,images,getattr(artifacts,'files',None),state,out/'temporal')
        except (OSError,ValueError,KeyError) as exc:
            write(out/'defer.json',dict(reason='Direct T2 input unavailable: '+str(exc),model_calls=0,physical_steps=0))
            return None
        write(out/'temporal/evidence.json',temporal)
        context['temporal_evidence']=temporal
        context['current_reference_geometry']=current_reference_context(getattr(artifacts,'latest',None),state)
        context['recovery_chain']=['T1 same target, up to40 measured physics steps','T2 direct Molmo move revision','T3 same high-level A']
        write(out/'context.json',context)
        response=self.choose(request(context,images),out/'model',[])
        write(out/'model-choice.json',response)
        if response['decision']!='revise':return None
        if source_state(hub.robot.state())!=state or record_digest(parent_receipt)!=context['parent_receipt_sha256']:
            raise ValueError('Direct revision entrance or parent changed')
        revision={k:deepcopy(response[k])for k in ('decision','reason','edits')}
        write(out/'direct-revision.json',revision)
        metadata=dict(source_step=state['step'],source_state_sha256=record_digest(state),
            original_goal=context['last_dispatched_absolute_goal'],observation_id=saved['observation_id'],
            observation_source_step=state['step'],candidate_manifest_sha256=record_digest(revision))
        child=build_direct_child(parent_plan,parent_stage,parent_receipt,state,metadata,revision)
        write(out/'direct-child-before-dispatch.json',child)
        if child['decision']!='prepared':
            write(out/'defer.json',dict(reason=child['reason'],model_calls=1,physical_steps=0));return None
        if getattr(grounder,'experimental_step_provider',None)is not None:
            raise ValueError('Another experimental provider is active')
        provider=DirectPoseProvider(hub.executor,child['stage'],state)
        origin=dict(kind='experimental_local_recovery',mode='direct_molmo_T2',parent_batch=batch-1,
            parent_receipt_sha256=context['parent_receipt_sha256'],revision_sha256=record_digest(response),
            child_before_dispatch_sha256=record_digest(child))
        artifacts.begin_execution(child['plan'],child['stage'],batch,submission=child['plan'],
            bound_submission=child['plan'],program_origin=origin)
        grounder.experimental_step_provider=provider
        try:
            receipt=execute_sketch(hub,grounder,child['plan'],batch-1,frozen_binding=child['stage'])
        except BaseException as exc:
            artifacts.interrupt_execution(exc)
            write(out/'interrupted.json',dict(error=f'{type(exc).__name__}: {exc}',actual_stop=source_state(hub.robot.state())))
            raise
        finally:
            del grounder.experimental_step_provider
        artifacts.finish_execution(receipt)
        remember_child_motion_failure(hub, receipt)
        if not receipt.get('commands_completed'):
            hub.episode_state.remember_route_failure(previous_stage_outcome(receipt))
        write(out/'receipt.json',receipt)
        write(out/'summary.json',dict(mode='direct_molmo_T2',parent_source_step=state['step'],
            final_step=hub.robot.steps,new_physical_steps=hub.robot.steps-state['step'],
            commands_completed=receipt.get('commands_completed'),original_numeric_goal_changed=True,
            original_intended_effect_status='not_independently_established',whole_task_success_certified=False,
            wall_s=time.perf_counter()-began,program_candidate_search=False,
            generation_s=response.get('generation_s'),fallback_on_failure='T3 same high-level A'))
        hub.emit(dict(event='experimental_local_recovery_finished',**origin,
            source_step=hub.robot.steps,commands_completed=receipt.get('commands_completed')))
        return dict(receipt=receipt,stage=child['stage'],plan=child['plan'])
