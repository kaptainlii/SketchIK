from pathlib import Path
from types import SimpleNamespace
import json
import run_seed0_regression as module


def setup(tmp_path,monkeypatch,results,manifests=None):
    monkeypatch.setattr(module,'ARTIFACTS',tmp_path)
    monkeypatch.setattr('sys.argv',['run_seed0_regression','--name','batch'])
    values=iter(manifests)if manifests else None
    monkeypatch.setattr(module,'code_manifest',lambda:next(values)if values else{'code':'fixed'})
    started=[]
    def start(argv,**kw):
        name=argv[argv.index('--run-name')+1];started.append(name)
        folder=tmp_path/name/'trial';folder.mkdir(parents=True)
        result=results[len(started)-1]
        (folder/'result.json').write_text(json.dumps(dict(status='finished',
            official_task_success=result,actions=10,wall_s=12.,network_excluded_wall_s=2.,effective_wall_s=10.)))
        return SimpleNamespace(returncode=0,poll=lambda:0)
    monkeypatch.setattr(module.subprocess,'Popen',start)
    return started


def test_failed_validation_does_not_start_whole_regression_suites(tmp_path,monkeypatch):
    started=setup(tmp_path,monkeypatch,[False])
    module.main()
    status=json.loads((tmp_path/'batch/status.json').read_text())
    assert len(started)==1 and status['status']=='validation_needs_review'
    assert status['whole_regression_suites_started']is False


def test_source_change_stops_before_another_trial_without_resetting_results(tmp_path,monkeypatch):
    started=setup(tmp_path,monkeypatch,[True],manifests=[{'code':'a'},{'code':'a'},{'code':'b'}])
    module.main()
    status=json.loads((tmp_path/'batch/status.json').read_text())
    assert status['status']=='source_changed'and len(started)==1
    assert len(status['completed'])==1


def test_two_successful_validations_precede_ordinary_then_swap_in_exact_order(tmp_path,monkeypatch):
    started=setup(tmp_path,monkeypatch,[True]*22)
    module.main()
    status=json.loads((tmp_path/'batch/status.json').read_text())
    assert status['status']=='all_cases_finished'and len(started)==22
    cases=status['completed']
    assert [c['task']for c in cases[:2]]==[3,9]
    assert [c['task']for c in cases[2:12]]==list(range(10))
    assert all(c['suite']=='libero_10'for c in cases[2:12])
    assert [c['task']for c in cases[12:]]==list(range(10))
    assert all(c['suite']=='libero_10_swap'for c in cases[12:])
    assert cases[0]['raw_wall_s']==12. and cases[0]['effective_wall_s']==10.


def test_resume_does_not_skip_a_recorded_failed_validation(tmp_path,monkeypatch):
    started=setup(tmp_path,monkeypatch,[False])
    module.main()
    monkeypatch.setattr('sys.argv',['run_seed0_regression','--name','batch','--resume'])
    module.main()
    assert len(started)==1
    assert json.loads((tmp_path/'batch/status.json').read_text())['status']=='validation_needs_review'


def test_resume_adopts_existing_case_without_starting_or_replaying_it(tmp_path,monkeypatch):
    started=setup(tmp_path,monkeypatch,[True]*22)
    start=module.subprocess.Popen
    def failed_launcher(argv,**kwargs):
        process=start(argv,**kwargs);process.returncode=1;return process
    monkeypatch.setattr(module.subprocess,'Popen',failed_launcher)
    module.main()
    assert len(started)==1
    monkeypatch.setattr(module.subprocess,'Popen',start)
    adopted=[]
    monkeypatch.setattr(module,'supervise_existing',lambda path,save:adopted.append(path)or 0)
    monkeypatch.setattr('sys.argv',['run_seed0_regression','--name','batch','--resume'])
    module.main()
    assert len(adopted)==1 and len(started)==22 and len(set(started))==22
    assert json.loads((tmp_path/'batch/status.json').read_text())['status']=='all_cases_finished'


def test_revalidate_failed_case_first_without_changing_whole_suite_order(tmp_path,monkeypatch):
    started=setup(tmp_path,monkeypatch,[True]*22)
    monkeypatch.setattr('sys.argv',['run_seed0_regression','--name','batch','--validation-order','9,3'])
    module.main()
    cases=json.loads((tmp_path/'batch/results.json').read_text())
    assert [c['task']for c in cases[:2]]==[9,3]
    assert [c['task']for c in cases[2:12]]==list(range(10))
    assert [c['task']for c in cases[12:]]==list(range(10))
