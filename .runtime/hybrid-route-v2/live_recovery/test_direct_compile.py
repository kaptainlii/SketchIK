"""Pure CPU contracts for independent zero-dispatch direct compile recovery."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import compile_recovery
from compile_failure import compile_failure_context, tier1_status, validate_compile_boundary
from direct_child import build_direct_child, build_direct_compile_child
from direct_recovery import DirectCoordinator, DirectPoseProvider
from sketchik.motion_record import record_digest, source_state
from test_child_stage import example


def case(t1=True):
    plan, stage, old, state, _ = deepcopy(example())
    goal = {'position': [.24, -.12, .8], 'quaternion_xyzw': [0., 0., 0., 1.]}
    prefix = deepcopy(old['steps'][:1])
    prefix[0]['result']['state'] = deepcopy(state)
    audit = {'binding': deepcopy(stage['selections'][1]), 'compiled_pose': deepcopy(goal),
        'execution_source_step': state['step'], 'execution_observation_id': 'original_entry',
        'source_step': state['step'], 'executed': False}
    failure = {'failure_stage': 'ik_path', 'error': 'No IK solution within 0.5mm / 0.5deg: best errors=(0.01, 0.02)',
               'executed': False, 'compiled_from_selection': audit}
    receipt = {'steps': prefix, 'source_step': state['step'], 'commands_completed': False,
        'failed_step_index': 1, 'failed_step': deepcopy(stage['plan']['steps'][1]),
        'failed_location': deepcopy(stage['locations'][1]), 'binding_failure': json.dumps(failure),
        'remaining_suffix_executed': False, 'recovery': []}
    if t1:
        receipt['recovery'] = [
            {'tier': 'T1', 'decision': 'retry_same_pose_IK', 'source_step': state['step'], 'absolute_goal_preserved': True},
            {'tier': 'T1', 'decision': 'same_pose_IK_rejected', 'source_step': state['step'],
             'failure': {'failure_stage': 'ik_path', 'executed': False,
                'compiled_pose': deepcopy(goal), 'error': failure['error']}}]
    observation = {'observation_id': 'original_entry', 'source_step': state['step'], 'state': deepcopy(state)}
    metadata = {'source_step': state['step'], 'source_state_sha256': record_digest(source_state(state)),
        'original_goal': goal, 'observation_id': 'current', 'observation_source_step': state['step'],
        'candidate_manifest_sha256': 'f' * 64}
    return plan, stage, receipt, state, observation, metadata


def revision(delta=None, via=None):
    edit = {'original_expanded_index': 1, 'offset_delta_m': delta if delta is not None else [.02, -.01, .03],
            'orientation': 'preserve'}
    if via is not None:
        edit['via'] = via
    return {'decision': 'revise', 'reason': 'Preserve the original intended object interaction and later events.', 'edits': [edit]}


def build(args, reply=None):
    plan, stage, receipt, state, observation, metadata = args
    return build_direct_compile_child(plan, stage, receipt, state, metadata,
                                      revision() if reply is None else reply, observation)


def test_zero_dispatch_context_has_no_fake_motion_and_distinct_goal_sources():
    args = case()
    before = deepcopy(args)
    plan, stage, receipt, state, observation, _ = args
    context = compile_failure_context(plan, stage, receipt, state, {'task': 'original task'}, observation)
    assert context['entry_kind'] == 'ik_compile_zero_dispatch'
    assert context['undispatched_absolute_goal'] != context['previous_completed_dispatched_goal']
    assert 'last_dispatched_absolute_goal' not in context
    assert context['compile_rejection']['motion_result'] is None
    assert context['compile_rejection']['actions_dispatched_for_rejected_point'] == 0
    assert context['tier1']['status'] == 'recorded_same_target_compile_rejected'
    assert [step['status'] for step in context['complete_original_steps']] == [
        'COMPLETED_PREFIX', 'IK_COMPILE_REJECTED_NOT_DISPATCHED', 'NOT_DISPATCHED', 'NOT_DISPATCHED']
    assert args == before


def test_model_packet_omits_only_redundant_program_proof_without_mutating_it():
    plan, stage, receipt, state, observation, _ = case()
    context = compile_failure_context(plan, stage, receipt, state, {'task': 'original task'}, observation)
    before = deepcopy(context)
    images = [{'label': 'same entrance', 'path': '/native/agentview.png'}]
    request = compile_recovery.request(context, images)
    public = json.loads(request['prompt'][len(compile_recovery.INSTRUCTIONS) + 1:])
    assert context == before
    proof = public.pop('program_boundary_proof_sha256')
    assert proof == record_digest(context['compile_boundary_proof'])
    assert public == {k: v for k, v in context.items() if k != 'compile_boundary_proof'}
    assert request['images'] == images
    assert 'compile_boundary_proof' not in public


def test_compile_child_is_independent_preserves_events_prefix_and_symbolic_suffix():
    args, reply = case(), revision(via=[{'offset_delta_m': [.01, .02, .04], 'orientation': 'preserve'}])
    before = deepcopy(args)
    child = build(args, reply)
    assert child['decision'] == 'prepared', child
    stage, provenance = child['stage'], child['stage']['child_recovery']
    assert [step['primitive'] for step in stage['plan']['steps']] == ['move', 'move', 'set_gripper', 'move']
    assert [loc['original_expanded_step_index'] for loc in stage['locations']] == [1, 1, 2, 3]
    assert stage['selections'][-2:] == args[1]['selections'][2:]
    assert stage['selections'][-1]['anchor']['kind'] == 'current_eef'
    assert 'position' not in stage['selections'][-1]
    assert provenance['completed_parent_prefix_indices'] == [0]
    assert provenance['parent_failure_receipt'] == args[2]
    assert len(provenance['parent_failure_receipt']['steps']) == 1
    assert provenance['original_target_dispatched'] is False
    assert provenance['original_goal_converged'] is None
    assert 'original_failed_result_unchanged' not in provenance
    assert provenance['original_compile_rejection_unchanged'] is True
    assert provenance['compile_boundary_proof']['tier1']['status'] == 'recorded_same_target_compile_rejected'
    assert provenance['parent_original_expressions'][1]['selection'] == args[1]['selections'][1]
    assert args == before
    # The old real-motion entry remains ineligible; no fabricated result bridge.
    assert build_direct_child(args[0], args[1], args[2], args[3], args[5], reply)['decision'] == 'defer'


@pytest.mark.parametrize('change', ['q', 'step', 'fingers', 'gripper', 'target', 'selection', 'location',
    'prefix', 'prefix_q', 'suffix', 'missing_mapping', 'already_dispatched', 'unexecuted_suffix',
    'contact_push', 'format', 'stale', 'permission', 'association', 'observed_contact'])
def test_non_ik_stale_ambiguous_or_changed_boundaries_defer_without_child(change):
    args = list(case())
    plan, stage, receipt, state, observation, metadata = args
    failure = json.loads(receipt['binding_failure'])
    if change == 'q': state['q'][0] += 1e-9
    elif change == 'step': state['step'] += 1
    elif change == 'fingers': state['finger_joint_positions'][0] += 1e-9
    elif change == 'gripper': state['gripper_command'] *= -1
    elif change == 'target': metadata['original_goal']['position'][0] += .001
    elif change == 'selection': failure['compiled_from_selection']['binding']['offset_m'][0] += .001
    elif change == 'location': receipt['failed_location']['waypoint_index'] += 1
    elif change == 'prefix': receipt['steps'][0]['completed'] = False
    elif change == 'prefix_q': receipt['steps'][0]['result']['state']['q'][0] += 1e-9
    elif change == 'suffix': stage['plan']['steps'][-1]['intent'] = 'different expression'
    elif change == 'missing_mapping': stage['cloud_views'].pop()
    elif change == 'already_dispatched': receipt['steps'].append({'expanded_step_index': 1, 'result': {'actions': 0}})
    elif change == 'unexecuted_suffix': receipt['remaining_suffix_executed'] = True
    elif change == 'contact_push':
        for value in [plan['steps'][0], stage['semantic_plan']['steps'][0],
                      stage['plan']['steps'][0], stage['plan']['steps'][1], receipt['failed_step']]:
            value['linear_push'] = {'direction': 'original'}
    elif change in ('format', 'stale', 'permission', 'association'):
        failure['failure_stage'] = {'format': 'parameters', 'stale': 'stale',
            'permission': 'permission', 'association': 'carried_contact'}[change]
    else: failure['observed_route_rejection'] = {'location': 'start'}
    receipt['binding_failure'] = json.dumps(failure)
    out = build(args)
    assert out['decision'] == 'defer' and out['actions'] == 0, (change, out)
    assert 'stage' not in out


def test_claimed_ik_stage_with_format_error_is_not_numerical_eligibility():
    args = list(case())
    failure = json.loads(args[2]['binding_failure'])
    failure['error'] = 'quaternion_xyzw must be unit length'
    args[2]['binding_failure'] = json.dumps(failure)
    assert build(args)['decision'] == 'defer'


def test_missing_t1_evidence_is_explicit_and_never_claimed_failed():
    args = case(t1=False)
    proof = validate_compile_boundary(*args[:4], args[4])
    assert proof['tier1']['status'] == 'not_established_from_records'
    assert proof['tier1']['same_target_numerical_rejections'] == []
    assert proof['tier1']['additional_T1_attempted_by_this_adapter'] is False
    args[2]['recovery'] = [{'tier': 'T1', 'decision': 'same_pose_IK_rejected',
        'source_step': 40, 'absolute_goal_preserved': True,
        'failure': {'failure_stage': 'ik_path', 'executed': False}}]
    proof = validate_compile_boundary(*args[:4], args[4])
    assert proof['tier1']['status'] == 'not_established_from_records'


def test_original_recorded_zero_dispatch_receipt_recognizes_native_paired_T1_shape():
    fixture = json.loads((Path(__file__).parent / 'fixtures/direct-compile-t1-zero-dispatch.json').read_text())
    receipt = fixture['original_receipt']
    before = deepcopy(receipt)
    failure = json.loads(receipt['binding_failure'])
    target = failure['compiled_from_selection']['compiled_pose']
    rejected = next(row for row in receipt['recovery'] if row['decision'] == 'same_pose_IK_rejected')
    assert 'absolute_goal_preserved' not in rejected
    status = tier1_status(receipt, target, receipt['source_step'])
    assert status['status'] == 'recorded_same_target_compile_rejected'
    assert status['same_target_numerical_rejections'] == [rejected]
    assert status['additional_T1_attempted_by_this_adapter'] is False
    assert receipt == before and receipt['steps'] == []


@pytest.mark.parametrize('change', ['source', 'goal', 'success'])
def test_mismatched_or_successful_t1_record_cannot_be_called_failed(change):
    args = list(case())
    event = args[2]['recovery'][-1]
    if change == 'source': event['source_step'] -= 1
    elif change == 'goal': event['failure']['compiled_pose']['position'][0] += .001
    else: event['decision'] = 'same_pose_IK_passed'
    assert build(args)['decision'] == 'defer'


@pytest.mark.parametrize('via_kind', ['none', 'same_goal', 'actual_placeholder'])
def test_same_rejected_goal_with_no_new_approach_is_zero_action_defer(via_kind):
    args = case()
    via = []
    if via_kind == 'same_goal': via = [{'offset_delta_m': [0., 0., 0.], 'orientation': 'preserve'}]
    elif via_kind == 'actual_placeholder':
        # The actual fixture orientation equals the original target orientation.
        delta = [a - b for a, b in zip(args[3]['position'], args[5]['original_goal']['position'])]
        via = [{'offset_delta_m': delta, 'orientation': 'preserve'}]
    out = build(args, revision(delta=[0., 0., 0.], via=via))
    assert out['decision'] == 'defer' and 'new approach' in out['reason']


def test_same_endpoint_after_real_changed_approach_is_allowed_but_four_vias_are_not():
    args = case()
    via = [{'offset_delta_m': [.02, .01, .03], 'orientation': 'preserve'}]
    assert build(args, revision(delta=[0., 0., 0.], via=via))['decision'] == 'prepared'
    assert build(args, revision(via=via * 4))['decision'] == 'defer'


def test_binary_event_edit_completed_prefix_edit_and_future_relative_via_are_rejected():
    args = case()
    for index in (0, 2):
        reply = revision()
        reply['edits'].append({'original_expanded_index': index, 'offset_delta_m': [.01, 0., 0.], 'orientation': 'preserve'})
        assert build(args, reply)['decision'] == 'defer'
    reply = revision()
    reply['edits'].append({'original_expanded_index': 3, 'offset_delta_m': [.01, 0., 0.],
        'orientation': 'preserve', 'via': [{'offset_delta_m': [.01, 0., 0.], 'orientation': 'preserve'}]})
    assert build(args, reply)['decision'] == 'defer'


def coordinator_case(tmp_path, choose, monkeypatch):
    args = case()
    plan, stage, receipt, state, observation, _ = args
    folder = tmp_path / 'observations/original_entry'
    folder.mkdir(parents=True)
    (folder / 'observation.json').write_text(json.dumps(observation))
    for camera in ('agentview', 'robot0_eye_in_hand'):
        for extension in ('png', 'npz'):
            (folder / (camera + '.' + extension)).write_bytes(b'CPU original native fixture')
    events, started, finished, returned = [], [], [], []
    hub = SimpleNamespace(run=tmp_path, robot=SimpleNamespace(steps=state['step'], done=False,
        state=lambda: deepcopy(state)), executor=object(),
        observe=lambda: ({'source_step': state['step'], 'observation_id': 'original_entry'}, []),
        emit=events.append, episode_state=SimpleNamespace(remember_route_failure=returned.append),
        single_last_motion_failure={'previous_actual_motion': 'unchanged'})
    grounder = SimpleNamespace(handoff={'task': 'original task', 'objects': []})
    artifacts = SimpleNamespace(begin_execution=lambda *a, **kw: started.append((a, kw)),
        finish_execution=finished.append, interrupt_execution=lambda error: pytest.fail(str(error)))

    def execute(actual_hub, actual_grounder, child_plan, batch, *, frozen_binding):
        assert isinstance(actual_grounder.experimental_step_provider, DirectPoseProvider)
        assert frozen_binding['child_recovery']['entry_kind'] == 'ik_compile_zero_dispatch'
        # Synthetic independent child compile rejection: no motion result, no
        # actual movement, and the original parent rejection is untouched.
        return {'commands_completed': False, 'steps': [], 'source_step': state['step'],
            'remaining_suffix_executed': False, 'binding_failure': 'child native IK rejected',
            'failed_step_index': 0}
    monkeypatch.setattr(compile_recovery, 'execute_sketch', execute)
    coordinator = DirectCoordinator(choose=choose, allow_compile_failures=True)
    kwargs = dict(hub=hub, grounder=grounder, artifacts=artifacts, parent_plan=plan,
                  parent_stage=stage, parent_receipt=receipt, batch=2)
    return coordinator, kwargs, args, started, finished, returned


def test_explicit_coordinator_seals_independent_child_and_returns_zero_action_failure_to_A(tmp_path, monkeypatch):
    requests = []
    def choose(request, folder, ids):
        requests.append(request)
        assert ids == [] and request['reply_contract'] == 'direct_move_revision_v1'
        assert 'undispatched_absolute_goal' in request['prompt']
        assert all('CURRENT unchanged' in row['label'] for row in request['images'])
        return revision()
    coordinator, kwargs, args, started, finished, returned = coordinator_case(tmp_path, choose, monkeypatch)
    before = deepcopy(args)
    result = coordinator(**kwargs)
    assert len(requests) == len(started) == len(finished) == len(returned) == 1
    assert result['receipt'] == finished[0]
    assert started[0][1]['program_origin']['mode'] == 'direct_molmo_compile_T2'
    assert args == before and len(args[2]['steps']) == 1
    assert kwargs['hub'].single_last_motion_failure == {'previous_actual_motion': 'unchanged'}
    assert not hasattr(kwargs['grounder'], 'experimental_step_provider')
    assert list(tmp_path.rglob('original-zero-dispatch-receipt.json'))
    assert not list(tmp_path.rglob('proposals'))


def test_compile_entry_is_disabled_by_default_and_never_calls_B(tmp_path, monkeypatch):
    coordinator, kwargs, _, started, _, _ = coordinator_case(tmp_path,
        lambda *args: pytest.fail('Default compile entry must not call B'), monkeypatch)
    coordinator.allow_compile_failures = False
    assert coordinator.compile_failure(**kwargs) is None
    assert not started
    assert coordinator(**kwargs) is None


@pytest.mark.parametrize('change', ['source', 'parent', 'observation', 'image'])
def test_changes_during_model_request_reject_before_child_dispatch(tmp_path, monkeypatch, change):
    holder = {}
    def choose(*args):
        kwargs = holder['kwargs']
        if change == 'source': holder['state']['q'][0] += 1e-9
        elif change == 'parent': kwargs['parent_stage']['selections'][-1]['offset_m'][0] += .001
        elif change == 'observation':
            path = tmp_path / 'observations/original_entry/observation.json'
            observation = json.loads(path.read_text())
            observation['state']['q'][0] += 1e-9
            path.write_text(json.dumps(observation))
        else:
            path = next((tmp_path / 'experimental_local_recovery').glob('*/unchanged-entrance/source-native/agentview.png'))
            path.write_bytes(b'changed after display')
        return revision()
    coordinator, kwargs, values, started, _, _ = coordinator_case(tmp_path, choose, monkeypatch)
    holder.update(kwargs=kwargs, state=values[3])
    with pytest.raises(ValueError): coordinator(**kwargs)
    assert not started


def test_noop_B_revision_retains_parent_and_dispatches_no_child(tmp_path, monkeypatch):
    coordinator, kwargs, values, started, _, _ = coordinator_case(tmp_path,
        lambda *args: revision(delta=[0., 0., 0.]), monkeypatch)
    before = deepcopy(values)
    assert coordinator(**kwargs) is None
    assert not started and values == before


def test_missing_original_execution_observation_defers_before_B(tmp_path, monkeypatch):
    coordinator, kwargs, _, started, _, _ = coordinator_case(tmp_path,
        lambda *args: pytest.fail('No original measured-q proof; cannot call B'), monkeypatch)
    (tmp_path / 'observations/original_entry/observation.json').unlink()
    assert coordinator(**kwargs) is None and not started


def test_missing_current_native_frame_defers_before_B_and_child(tmp_path, monkeypatch):
    coordinator, kwargs, _, started, _, _ = coordinator_case(tmp_path,
        lambda *args: pytest.fail('No current native image; cannot call B'), monkeypatch)
    (tmp_path / 'observations/original_entry/agentview.png').unlink()
    assert coordinator(**kwargs) is None and not started


def test_ik_endpoint_compile_failure_is_eligible_under_same_explicit_boundary():
    args = case()
    failure = json.loads(args[2]['binding_failure'])
    failure['failure_stage'] = 'ik_endpoint'
    args[2]['binding_failure'] = json.dumps(failure)
    assert build(args)['decision'] == 'prepared'
