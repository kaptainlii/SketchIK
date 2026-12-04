"""Live coordinator, real child builder and standard runner over an in-memory robot."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

import coordinator
from sketchik.motion_record import record_digest, seal_motion, source_state
from test_child_stage import example


def case(tmp_path, monkeypatch, decision, *, include_terminal=False):
    plan, stage, receipt, state, meta = example()
    if include_terminal:
        for data in (plan, stage['semantic_plan'], stage['plan']):
            data['hard_constraints'] = []
        if decision == 'ineligible_terminal':
            stage['conditions'][2] = {'kind':'previous_motion_converged'}
    if decision == 'zero_physics':
        receipt['steps'][-1]['result']['actions'] = 0
    elif decision == 'nonmotion_failure':
        receipt['steps'][-1]['recovery_failure']['failure_stage'] = 'carried_contact'
    elif decision == 'linear_push':
        stage['plan']['steps'][1]['linear_push'] = {'direction': 'original'}
    elif decision == 'changed_goal':
        import math
        receipt['steps'][-1]['parameters'] = deepcopy(receipt['steps'][-1]['parameters'])
        receipt['steps'][-1]['parameters']['position'][0] = math.nextafter(
            receipt['steps'][-1]['parameters']['position'][0], math.inf)
    elif decision == 'equivalent_goal':
        receipt['steps'][-1]['parameters'] = deepcopy(receipt['steps'][-1]['parameters'])
        receipt['steps'][-1]['parameters']['quaternion_xyzw'] = [0., 0., 0., -1.]
    original = deepcopy((plan, stage, receipt))
    state['official_success'] = True
    log = []
    robot = SimpleNamespace(steps=state['step'], max_steps=400, done=False, state=lambda:deepcopy(state))
    def observe():
        oid = 'stopped' if robot.steps == 40 else f'obs_{robot.steps}'
        folder = tmp_path/'observations'/oid
        folder.mkdir(parents=True, exist_ok=True)
        for cam in ['agentview', 'robot0_eye_in_hand']:
            for ext in ['png', 'npz']:
                (folder/f'{cam}.{ext}').write_bytes(b'public native image fixture')
        return dict(observation_id=oid, source_step=robot.steps, state=source_state(state)), []
    def advance(name):
        log.append(name)
        robot.steps += 1
        state['step'] = robot.steps
        return dict(converged=True, actions=1, state=deepcopy(state))
    executor = SimpleNamespace(execute_prepared_motion=lambda *a, **kw:advance('native'),
                               move=lambda **kw:advance('suffix-move'))
    epoch = []
    def opening(**parameters):
        assert parameters == {'command': 'open'} and not epoch and hub.carried_target_id == 'item'
        state['gripper_command'] = -1.
        return advance('open')
    executor.set_gripper = opening
    episode_state = SimpleNamespace(begin_stage=lambda *_:None, record_gripper_event=lambda *a:epoch.append(a),
                                    retire_route_failure=lambda *_:None)
    ref = {'validity':'active', 'object_id':'item', 'local_xyz_m':[[.01,.02,.03]]}
    hub = SimpleNamespace(run=tmp_path, robot=robot, observe=observe, executor=executor,
                          carried_surface_reference=deepcopy(ref), carried_target_id='item', episode_state=episode_state,
                          emit=lambda x:None, journal=SimpleNamespace(mark_moved=lambda *_:None, sync_observations=lambda *_:None))
    def standard_compile(stage, i, desc, folder):
        original_index = stage['locations'][i]['original_expanded_step_index']
        assert original_index >= 2
        if decision == 'terminal':
            assert not hasattr(grounder, 'experimental_step_provider')
        if original_index == 2:
            return dict(parameters={'command':'open'})
        assert hub.carried_target_id is None and hub.carried_surface_reference is None and len(epoch)==1
        assert stage['selections'][i]['anchor']['kind']=='current_eef'
        offset=stage['selections'][i]['offset_m']
        return dict(parameters=dict(position=[v+d for v,d in zip(state['position'],offset)],
                                    quaternion_xyzw=deepcopy(state['quaternion_xyzw'])))
    grounder = SimpleNamespace(handoff=dict(task='Original task',objects=[dict(object_id='item',
                  description='Distinct original item', official_success=True)]),
                  compile_step=standard_compile, record_execution=lambda r:log.append(('receipt', r['expanded_step_index'])))
    def begin(*a, **kw):
        assert kw['program_origin']['parent_receipt_sha256']==record_digest(original[2])
        assert kw['program_origin']['kind']=='experimental_local_recovery'
        log.append('begin')
    artifacts = SimpleNamespace(begin_execution=begin,finish_execution=lambda r:log.append('finish'),
                                interrupt_execution=lambda e:log.append('interrupt'))
    def gen(ex, actual, goal, fixture, held, out, **kwargs):
        assert goal==meta['original_goal'] and held.tolist() == ref['local_xyz_m']
        assert ex is executor and actual==source_state(state)
        out.mkdir()
        path=out/'fixture-motion.json';path.write_bytes(b'{}')
        rows=[dict(candidate_id='C1',kind='self-motion',brief_route='different arm shape',phase1_native_file=str(path))]
        manifest=dict(candidates=rows,display_candidate_ids=['C1'],shown_rows=rows,program_choice='C1',
                      program_ranking=['C1'])
        (out/'fixture-numeric.json').write_text(json.dumps(manifest))
        return manifest, rows
    class Provider:
        def __init__(self, *args, **kwargs):
            assert args[2]=='C1' and decision!='terminal'
            if include_terminal and decision=='nonzero':
                pool=json.loads(next(tmp_path.rglob('strategy-pool.json')).read_text())
                assert kwargs['expected_manifest_sha256']==record_digest(pool)==record_digest(args[1])
                original_pool=json.loads(next(tmp_path.rglob('fixture-numeric.json')).read_text())
                assert record_digest(pool)!=record_digest(original_pool)
                assert pool['numerical_manifest_sha256']==record_digest(original_pool)
        def prepare(self, stage, i, desc, folder):
            if i>=2:return None
            assert hub.carried_surface_reference==ref and not epoch
            m=seal_motion(dict(executor_identity=id(executor),source_state=source_state(state),trajectory=[state['q']]))
            return dict(compiled=dict(compiled_motion=m,parameters=deepcopy(stage['selections'][i])),
                        complete=lambda *_:True,stop_condition=None)
    monkeypatch.setattr(coordinator,'NativeProvider',Provider)
    def choose(req, folder, ids):
        log.append('choose')
        assert 'official_success' not in req['prompt'] and 'Distinct original item' in req['prompt']
        assert all(key in req['prompt'] for key in ('CURRENT_STOPPED_TARGET_NOT_REACHED','NOT_DISPATCHED','COMPLETED_BEFORE_STOP'))
        sealed=json.loads((folder.parent/'child-before-choice.json').read_text())
        assert sealed['stage_sha256']==record_digest(sealed['stage'])
        assert sealed['stage']['selections'][2:]==stage['selections'][2:]
        assert sealed['stage']['child_recovery']['completed_parent_prefix_indices']==[0]
        assert state['step']==40 and not epoch and hub.carried_surface_reference==ref
        if include_terminal:
            terminal_file=folder.parent/'terminal-child-before-choice.json'
            if decision=='ineligible_terminal':
                assert 'C0' not in ids and not terminal_file.exists()
            else:
                terminal=json.loads(terminal_file.read_text())
                pool=json.loads((folder.parent/'strategy-pool.json').read_text())
                numeric=json.loads((folder.parent/'proposals/fixture-numeric.json').read_text())
                assert set(ids)=={'C0','C1'} and ids==pool['display_candidate_ids']
                assert 'C0' not in numeric['display_candidate_ids']
                assert terminal['stage_sha256']==record_digest(terminal['stage'])
                provenance=terminal['stage']['child_recovery']
                assert provenance['candidate_manifest_sha256']==sealed['stage']['child_recovery']['candidate_manifest_sha256']==record_digest(pool)
                assert provenance['parent_failure_receipt']==receipt and provenance['original_goal_converged'] is False
                assert [a['primitive'] for a in terminal['plan']['steps']]==['set_gripper','move']
                assert terminal['stage']['selections']==stage['selections'][2:]
                assert terminal['stage']['execution_receipts']==[]
                return dict(decision='select',candidate_id='C0' if decision=='terminal' else 'C1')
        if decision=='defer':return dict(decision='defer')
        if decision=='stale':state['q'][0]=.04
        return dict(decision='select',candidate_id=ids[0])
    run=coordinator.Coordinator(choose=choose,generate_proposals=gen, **({'include_terminal':True} if include_terminal else {}))
    def invoke():
        return run(hub=hub,grounder=grounder,artifacts=artifacts,parent_plan=plan,parent_stage=stage,parent_receipt=receipt,batch=2)
    def unchanged():assert (plan,stage,receipt)==original
    return invoke,unchanged,log,epoch,grounder,hub


@pytest.mark.parametrize('decision',['defer','stale','select'])
def test_presealed_complete_child_only_dispatches_after_valid_choice(tmp_path,monkeypatch,decision):
    invoke,unchanged,log,epoch,grounder,hub=case(tmp_path,monkeypatch,decision)
    if decision=='stale':
        with pytest.raises(ValueError,match='source changed'):invoke()
    else:
        result=invoke()
        if decision=='select':
            assert result['receipt']['commands_completed']
            assert [s['primitive'] for s in result['receipt']['steps']]==['move','move','set_gripper','move']
        else:assert result is None
    unchanged()
    if decision=='select':
        assert log==['choose','begin','native',('receipt',0),'native',('receipt',1),'open',('receipt',2),'suffix-move',('receipt',3),'finish']
        assert epoch==[(43,'open','item')] and hub.robot.steps==44
    else:
        assert log==['choose'] and not epoch and hub.robot.steps==40
    assert not hasattr(grounder,'experimental_step_provider')


def test_interrupted_standard_child_is_recorded_and_never_retried(tmp_path,monkeypatch):
    invoke,unchanged,log,epoch,grounder,hub=case(tmp_path,monkeypatch,'select')
    def failing(*a,**kw):
        assert hasattr(grounder,'experimental_step_provider')
        hub.executor.execute_prepared_motion(None)
        raise RuntimeError('interrupted child')
    monkeypatch.setattr(coordinator,'execute_sketch',failing)
    with pytest.raises(RuntimeError,match='interrupted child'):invoke()
    unchanged()
    assert log==['choose','begin','native','interrupt'] and not epoch
    assert not hasattr(grounder,'experimental_step_provider')
    interrupted, = tmp_path.rglob('interrupted.json')
    assert json.loads(interrupted.read_text())['actual_stop']['step']==41


@pytest.mark.parametrize('reason', ['zero_physics', 'nonmotion_failure', 'linear_push', 'changed_goal'])
def test_ineligible_failure_skips_geometric_search_and_model(tmp_path, monkeypatch, reason):
    invoke, unchanged, log, epoch, grounder, hub = case(tmp_path, monkeypatch, reason)
    assert invoke() is None
    unchanged()
    assert log == [] and epoch == [] and hub.robot.steps == 40
    assert not list(tmp_path.rglob('fixture-motion.json'))
    deferred, = tmp_path.rglob('defer.json')
    assert json.loads(deferred.read_text())['model_calls'] == 0


def test_equivalent_goal_reaches_choice_without_rewriting_parent(tmp_path, monkeypatch):
    invoke, unchanged, log, epoch, grounder, hub = case(tmp_path, monkeypatch, 'equivalent_goal')
    result = invoke()
    unchanged()
    assert result['receipt']['commands_completed']
    assert log.count('choose') == 1
    proof, = tmp_path.rglob('goal-representation-equivalence.json')
    assert json.loads(proof.read_text())['goal_moved'] is False

@pytest.mark.parametrize('decision',['terminal','nonzero','ineligible_terminal'])
def test_explicit_terminal_family_and_nonzero_family_share_one_choice(tmp_path,monkeypatch,decision):
    invoke,unchanged,log,epoch,grounder,hub=case(tmp_path,monkeypatch,decision,include_terminal=True)
    result=invoke()
    unchanged()
    assert log.count('choose')==1 and log.count('begin')==1 and log.count('finish')==1
    assert result['receipt']['commands_completed'] and log.count('open')==1 and log.count('suffix-move')==1
    assert not hasattr(grounder,'experimental_step_provider')
    assert hub.carried_target_id is None and hub.carried_surface_reference is None
    if decision=='terminal':
        assert log==['choose','begin','open',('receipt',0),'suffix-move',('receipt',1),'finish']
        assert epoch==[(41,'open','item')] and hub.robot.steps==42
        assert result['receipt']['steps'][-1]['parameters']['position']==pytest.approx([.1,.2,.43])
        presealed=json.loads(next(tmp_path.rglob('terminal-child-before-choice.json')).read_text())
        assert result['stage']==presealed['stage']
    else:
        assert log.count('native')==2 and epoch==[(43,'open','item')]
