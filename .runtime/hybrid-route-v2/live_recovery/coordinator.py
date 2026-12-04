"""Explicit experimental T2 child, using standard dispatch and reference effects.

No task identity, coordinates, evaluator facts, old successful trajectories or
model prompt edits enter this adapter. A normal successful stage never calls it.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(HERE), str(BASE)]
from failure_packet import failure_context, request
from child_stage import build_child_stage, check_parent_goal_representations
from terminal_child import build_terminal_child_stage
from native_provider import NativeProvider
from local_choice import LocalChoice, write
from proposals import generate
from temporal_evidence import collect as collect_temporal_evidence
from numerics import ns, compile_actual_approach, approach_complete
compile_self_motion = ns.compile_self_motion
actual_hold_guard = ns.actual_hold_guard
phase_complete = ns.phase_complete
from sketchik.motion_record import source_state, record_digest
from sketchik.tools import public
from sketchik.task_execution import execute_sketch, previous_stage_outcome


def snapshot(hub, actual, folder):
    """Save real dual native RGBD, with no physics advancement or new viewpoint."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    if source_state(hub.robot.state()) != source_state(actual):
        raise ValueError('Snapshot entrance changed')
    description, _ = hub.observe()
    if (description['source_step'] != actual['step']
            or source_state(hub.robot.state()) != source_state(actual)):
        raise ValueError('Observation changed the actual snapshot entrance')
    source = hub.run/'observations'/description['observation_id']
    native = folder/'source-native'; native.mkdir()
    for camera in ('agentview','robot0_eye_in_hand'):
        for ext in ('png','npz'):
            shutil.copy2(source/f'{camera}.{ext}', native/f'{camera}.{ext}')
    write(folder/'source_state.json', source_state(actual))
    write(folder/'actual-state.json', public(actual))
    write(folder/'observation.json', description)
    hashes = {str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob('*') if p.is_file()}
    proof = dict(state=public(actual), native_dual_RGBD_saved=True,
        source_state_sha256=record_digest(source_state(actual)),
        observation_id=description['observation_id'], fixture=str(folder.resolve()),
        file_sha256=hashes, physical_steps_advanced=0)
    write(folder/'snapshot.json', proof)
    return proof


class Coordinator:
    def __init__(self, *, worker=None, choose=None, generate_proposals=generate,
                 profile=None, profile_sha256=None, audit_actual=True,
                 audit_budget_s=40.,include_terminal=False):
        self.choose = choose if choose is not None else LocalChoice(worker)
        self.generate = generate_proposals
        self.profile = Path(profile).resolve() if profile else None
        self.profile_sha256 = profile_sha256
        self.audit_actual = audit_actual
        self.audit_budget_s = audit_budget_s
        self.include_terminal = include_terminal

    def _offset(self):
        if self.profile is None:
            return None
        if not self.profile_sha256 or hashlib.sha256(self.profile.read_bytes()).hexdigest()!=self.profile_sha256:
            raise ValueError('Explicit depth profile bytes changed or are unbound')
        return json.loads(self.profile.read_text())['depth_sample_offset_px']

    def __call__(self, *, hub, grounder, artifacts, parent_plan, parent_stage, parent_receipt, batch):
        choice=getattr(self,'native_choice',self.choose)
        if hasattr(choice,'bind_robot'):choice.bind_robot(hub)
        if hub.robot.done:
            return None
        state = source_state(hub.robot.state())
        out = hub.run/'experimental_local_recovery'/f'parent_{batch-1:03d}_step_{state["step"]}'
        out.mkdir(parents=True, exist_ok=False)
        began = time.perf_counter()
        try:
            context = failure_context(parent_plan,parent_stage,parent_receipt,state,grounder.handoff)
            goal_equivalence = check_parent_goal_representations(
                parent_receipt, context['last_dispatched_absolute_goal'])
            offset = self._offset()
        except (ValueError,KeyError,TypeError) as exc:
            write(out/'defer.json', dict(reason=str(exc), physical_steps=0, model_calls=0))
            return None
        write(out/'parent-failure.json', parent_receipt)
        write(out/'context.json', context)
        write(out/'goal-representation-equivalence.json', goal_equivalence)
        stopped = snapshot(hub, state, out/'stopped')
        temporal, images = collect_temporal_evidence(
            hub.run, parent_receipt, state, stopped['fixture'], out/'temporal')
        context['temporal_evidence'] = temporal
        write(out/'context.json', context)
        # Only use an explicitly active template as a soft near-template group;
        # it is never a verified identity or a new attachment certificate.
        ref = getattr(hub,'carried_surface_reference',None) or {}
        held = np.asarray(ref.get('local_xyz_m',[]) if ref.get('validity')=='active' else [],float)
        if not held.size: held = np.empty((0,3))
        manifest, rows = self.generate(hub.executor,state,context['last_dispatched_absolute_goal'],
            Path(stopped['fixture']),held,out/'proposals',depth_sample_offset_px=offset,
            audit_budget_s=self.audit_budget_s)
        # Keep the numerical pool immutable. An optional second family accepts
        # the measured terminal explicitly; it never reports the old goal reached.
        numerical_manifest_hash = record_digest(manifest)
        terminal = None
        if self.include_terminal:
            probe_metadata = dict(source_state_sha256=record_digest(state),source_step=state['step'],
                original_goal=context['last_dispatched_absolute_goal'],
                candidate_manifest_sha256=numerical_manifest_hash,
                observation_id=stopped['observation_id'],observation_source_step=state['step'])
            probe = build_terminal_child_stage(parent_plan,parent_stage,parent_receipt,state,probe_metadata)
            write(out/'terminal-eligibility.json',probe)
            if probe['decision']=='prepared':
                manifest = deepcopy(manifest)
                terminal = dict(candidate_id='C0',kind='explicit_acceptance_of_actual_terminal',
                    original_goal=deepcopy(context['last_dispatched_absolute_goal']),
                    pose={k:deepcopy(state[k]) for k in ('position','quaternion_xyzw')},
                    brief_route=dict(replacement_motion_steps=0,original_numeric_goal_reached=False,
                        scope='Propose that the measured pose already suffices for the original remaining actions; no grasp/support/task certificate'),
                    brief_open=dict(status='not_audited',remaining_original_events='All original unexecuted events retained in a presealed child; completed prefix never replays'))
                numerical_ids=manifest.get('program_ranking',manifest['display_candidate_ids'])[:2]
                by_id={r['candidate_id']:r for r in manifest['shown_rows']}
                manifest['candidates']=[*manifest['candidates'],terminal]
                manifest['display_candidate_ids']=['C0',*numerical_ids]
                manifest['shown_rows']=[terminal,*[by_id[cid] for cid in numerical_ids]]
                manifest['numerical_manifest_sha256']=numerical_manifest_hash
                manifest['terminal_requires_explicit_model_selection']=True
                manifest['order_rule']='C0 first, followed by the first two numerical program-ranked proposals; not an order-blind comparison'
                rows=[*rows,terminal]
                write(out/'strategy-pool.json',manifest)
        manifest_hash = record_digest(manifest)
        metadata = dict(source_state_sha256=record_digest(state),source_step=state['step'],
            original_goal=context['last_dispatched_absolute_goal'],
            candidate_manifest_sha256=manifest_hash,
            observation_id=stopped['observation_id'],observation_source_step=state['step'])
        # The entire original remaining sequence belongs to the proposal BEFORE
        # the model chooses a route. A late append of an unreviewed suffix is not used.
        child = build_child_stage(parent_plan,parent_stage,parent_receipt,state,metadata)
        write(out/'child-before-choice.json', child)
        terminal_child = (build_terminal_child_stage(parent_plan,parent_stage,parent_receipt,state,metadata)
            if terminal is not None else None)
        if terminal_child is not None:
            write(out/'terminal-child-before-choice.json',terminal_child)
        if child['decision']!='prepared' or not manifest['display_candidate_ids']:
            write(out/'defer.json',dict(reason=child.get('reason','No connected proposals'),physical_steps=0,model_calls=0))
            return None
        shown = [{k:deepcopy(r[k]) for k in ('candidate_id','kind','pose','brief_route','brief_open') if k in r}
            for r in manifest['shown_rows']]
        req = request(context,shown,images)
        choice = self.choose(req,out/'model',manifest['display_candidate_ids'])
        write(out/'model-choice.json',choice)
        if choice['decision']!='select':
            return None
        if record_digest(manifest)!=manifest_hash or source_state(hub.robot.state())!=state:
            raise ValueError('Selected proposal or real source changed during model request')
        selected = next(r for r in rows if r['candidate_id']==choice['candidate_id'])
        terminal_selected = terminal is not None and choice['candidate_id']=='C0'
        if terminal_selected:
            if terminal_child['decision']!='prepared':
                raise ValueError('Selected terminal child was not sealed before choice')
            child = terminal_child

        def actual_audit(actual, saved, compiled, folder):
            from t2_choice_candidates_v2 import summarize
            from conservative_evidence import ConservativeEvidence as Evidence
            from cpu_math import blas_scope,blas_control
            from t2_choice_candidates import restore
            started = time.perf_counter()
            current_ref = getattr(hub,'carried_surface_reference',None) or {}
            current_held = np.asarray(current_ref.get('local_xyz_m',[])
                if current_ref.get('validity')=='active' else [],float)
            if not current_held.size:
                current_held = np.empty((0,3))
            with restore(hub.executor.ik),blas_scope():
                evidence = Evidence(hub.executor.ik,source_state(actual),Path(saved['fixture']),current_held,
                    depth_sample_offset_px=offset)
                checks = [evidence.compare(q) for q in compiled['artifact']['trajectory']]
                summary = summarize(checks)
            write(Path(folder)/'actual-pre-soft-audit.json',dict(source_step=actual['step'],
                summary=summary, wall_s=time.perf_counter()-started,
                checked_native=len(checks), required_native=len(compiled['artifact']['trajectory']),
                profile_file_sha256=self.profile_sha256, hard_veto=False,
                blas_control=blas_control(),
                held_reference={k:public(current_ref[k]) for k in
                    ('object_id','reference_id','grasp_epoch','relation_revision','validity') if k in current_ref},
                held_reference_points=len(current_held),
                held_reference_scope='Current actual-pre active template only; suspended/absent uses no template; no new holding identity certificate'))

        provider = None if terminal_selected else NativeProvider(hub.executor,manifest,choice['candidate_id'],
            Path(selected['phase1_native_file']).read_bytes(),state,
            expected_manifest_sha256=manifest_hash,compile_self_motion=compile_self_motion,
            actual_hold_guard=actual_hold_guard,phase_complete=phase_complete,
            compile_actual_approach=compile_actual_approach,approach_complete=approach_complete,
            on_actual_pre=lambda actual,folder:snapshot(hub,actual,folder),
            audit_actual_approach=actual_audit if self.audit_actual else None,
            expected_child_stage_sha256=child['stage_sha256'])
        old_provider = getattr(grounder,'experimental_step_provider',None)
        if old_provider is not None:
            raise ValueError('Another experimental step provider is installed')
        if record_digest(parent_receipt)!=context['parent_receipt_sha256']:
            raise ValueError('Original failed receipt changed')
        origin = dict(kind='experimental_local_recovery',parent_batch=batch-1,
            parent_receipt_sha256=context['parent_receipt_sha256'],
            original_expanded_index=context['actual_stop']['original_expanded_index'],
            candidate_id=choice['candidate_id'],manifest_sha256=manifest_hash,
            child_before_choice_sha256=record_digest(child))
        artifacts.begin_execution(child['plan'],child['stage'],batch,
            submission=child['plan'],bound_submission=child['plan'],program_origin=origin)
        if provider is not None:
            grounder.experimental_step_provider = provider
        try:
            receipt = execute_sketch(hub,grounder,child['plan'],batch-1,frozen_binding=child['stage'])
        except BaseException as exc:
            artifacts.interrupt_execution(exc)
            write(out/'interrupted.json',dict(error=f'{type(exc).__name__}: {exc}',
                actual_stop=public(hub.robot.state()),completed_parent_replayed=False))
            raise
        finally:
            if provider is not None:
                del grounder.experimental_step_provider
        artifacts.finish_execution(receipt)
        if not receipt.get('commands_completed'):
            hub.episode_state.remember_route_failure(previous_stage_outcome(receipt))
        for item in receipt.get('steps',[]):
            if item.get('result',{}).get('converged') is False:
                hub.single_last_motion_failure = dict(failure_stage='motion',executed=True,
                    actual_motion=item['result'],original_absolute_goal=item['parameters'])
        write(out/'receipt.json',receipt)
        write(out/'summary.json',dict(parent_source_step=state['step'],final_step=hub.robot.steps,
            new_physical_steps=hub.robot.steps-state['step'],commands_completed=receipt.get('commands_completed'),
            whole_task_success_certified=False,program_and_B_same_choice=choice['candidate_id']==manifest['program_choice'],
            recovery_kind='terminal_acceptance_and_original_suffix' if terminal_selected else 'original_goal_retry_then_suffix',
            original_parent_goal_reached=(False if terminal_selected else
                all(s.get('completed') is True for s in receipt.get('steps', [])[:2])
                and len(receipt.get('steps', []))>=2),
            original_intended_effect_status='not_independently_established',
            wall_s=time.perf_counter()-began,source_scope='Same live parent failure; no reset, old candidate resurrection or completed prefix replay',
            parent_hash=context['parent_receipt_sha256']))
        hub.emit(dict(event='experimental_local_recovery_finished',**origin,
            source_step=hub.robot.steps,commands_completed=receipt.get('commands_completed')))
        return dict(receipt=receipt,stage=child['stage'],plan=child['plan'])
