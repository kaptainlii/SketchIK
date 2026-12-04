"""The experimental launcher must not import its solver before GPU preflight."""
from types import SimpleNamespace
import sys
import pytest
import run_task


@pytest.mark.parametrize('preflight_ok',[True,False])
@pytest.mark.parametrize('custom_factory',[True,False])
def test_original_GPU_preflight_precedes_backend_construction_and_is_restored(monkeypatch,preflight_ok,custom_factory):
    from sketchik import runtime,task_trial,single_agent
    calls=[]
    def original_configure(*a,**kw):
        calls.append('GPU_preflight')
        if not preflight_ok:raise RuntimeError('GPU busy')
        return {'gpu':'original verified binding'}
    def original_run(*a,**kw):
        assert calls==['GPU_preflight','backend']
        assert kw['experimental_recovery'] is backend
        calls.append('single_A')
    backend=object()
    def construct(**kw):
        assert calls==['GPU_preflight']
        assert kw['include_terminal'] is True
        calls.append('backend');return backend
    def main():
        assert task_trial is sys.modules['sketchik.task_trial']
        assert runtime.configure(None,'selected_GPU')=={'gpu':'original verified binding'}
        single_agent.run_single_agent(None)
    monkeypatch.setattr(runtime,'configure',original_configure)
    monkeypatch.setattr(single_agent,'run_single_agent',original_run)
    monkeypatch.setattr(task_trial,'main',main)
    monkeypatch.setitem(sys.modules,'coordinator',SimpleNamespace(Coordinator=construct))
    monkeypatch.setattr(sys,'argv',['run_task','--worker','/unused/local-worker','--terminal-acceptance','--','--task','3'])
    saved=sys.argv
    if preflight_ok:
        run_task.main(backend_factory=construct if custom_factory else None);assert calls==['GPU_preflight','backend','single_A']
    else:
        with pytest.raises(RuntimeError,match='GPU busy'):run_task.main(backend_factory=construct if custom_factory else None)
        assert calls==['GPU_preflight']
    assert runtime.configure is original_configure
    assert single_agent.run_single_agent is original_run
    assert sys.argv is saved


def test_compile_recovery_requires_explicit_direct_mode_before_any_launch(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_task', '--worker', '/unused', '--direct-compile-recovery'])
    with pytest.raises(SystemExit) as stopped:
        run_task.main(backend_factory=lambda **kw: pytest.fail('Invalid flags must not construct backend'))
    assert stopped.value.code == 2


@pytest.mark.parametrize('compile_enabled', [False, True])
@pytest.mark.parametrize('custom_factory', [False, True])
def test_direct_compile_flag_is_explicitly_forwarded_after_preflight(monkeypatch, compile_enabled, custom_factory):
    from sketchik import runtime, task_trial, single_agent
    calls, options = [], []
    def configure(*args, **kwargs):
        calls.append('preflight')
        return {}
    backend = object()
    def factory(**kwargs):
        assert calls == ['preflight']
        options.append(kwargs)
        return backend
    def main():
        runtime.configure(None, 'selected_GPU')
        assert single_agent.run_single_agent(None) == 'called original'
    def original(*args, **kwargs):
        assert kwargs['experimental_recovery'] is backend
        return 'called original'
    monkeypatch.setattr(runtime, 'configure', configure)
    monkeypatch.setattr(task_trial, 'main', main)
    monkeypatch.setattr(single_agent, 'run_single_agent', original)
    monkeypatch.setitem(sys.modules, 'direct_recovery', SimpleNamespace(DirectCoordinator=factory))
    argv = ['run_task', '--recovery-provider','local','--worker', '/unused', '--direct-molmo']
    if compile_enabled: argv.append('--direct-compile-recovery')
    monkeypatch.setattr(sys, 'argv', argv)
    run_task.main(backend_factory=factory if custom_factory else None)
    assert len(options) == 1
    assert options[0]['allow_compile_failures'] is compile_enabled
    if custom_factory:
        assert options[0]['direct_molmo'] is True
    assert runtime.configure is configure and single_agent.run_single_agent is original


@pytest.mark.parametrize('bounded_enabled', [False, True])
@pytest.mark.parametrize('raise_in_original', [False, True])
def test_bounded_flag_wraps_only_actual_single_A_executor_and_never_factory(monkeypatch, bounded_enabled, raise_in_original):
    from sketchik import runtime, task_trial, single_agent
    from test_bounded_gripper import fixture
    instance, _, _ = fixture()
    hub = SimpleNamespace(executor=instance, emit=lambda row: None)
    originals = {name: getattr(instance, name) for name in ['prepare_motion', 'execute_prepared_motion', 'wait', 'set_gripper']}
    backend, factory_options, calls = object(), [], []
    def configure(*args, **kwargs): calls.append('preflight'); return {}
    def factory(**kwargs):
        assert calls == ['preflight']
        assert 'bounded_measurement' not in kwargs
        factory_options.append(kwargs); calls.append('factory'); return backend
    def original(actual_hub, *args, **kwargs):
        assert actual_hub is hub and kwargs['experimental_recovery'] is backend
        assert calls == ['preflight', 'factory']
        calls.append('single_A')
        for name, before in originals.items():
            assert (getattr(instance, name) != before) is bounded_enabled
        if raise_in_original: raise RuntimeError('Original single A fault')
        return 'unchanged original result'
    def main():
        runtime.configure(None, 'selected_GPU')
        return single_agent.run_single_agent(hub)
    monkeypatch.setattr(runtime, 'configure', configure)
    monkeypatch.setattr(task_trial, 'main', main)
    monkeypatch.setattr(single_agent, 'run_single_agent', original)
    argv = ['run_task', '--worker', '/unused']
    if bounded_enabled: argv.append('--bounded-measurement')
    monkeypatch.setattr(sys, 'argv', argv)
    if raise_in_original:
        with pytest.raises(RuntimeError, match='Original single A fault'): run_task.main(backend_factory=factory)
    else: run_task.main(backend_factory=factory)
    assert calls == ['preflight', 'factory', 'single_A'] and len(factory_options) == 1
    for name, before in originals.items(): assert getattr(instance, name) == before
    assert runtime.configure is configure and single_agent.run_single_agent is original
