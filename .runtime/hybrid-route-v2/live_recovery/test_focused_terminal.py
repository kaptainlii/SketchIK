"""CPU orchestration contract; no worker/model, simulator or whole task."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

from PIL import Image
import pytest

import focused_terminal as module
from sketchik.motion_record import record_digest
from test_terminal_child import case as terminal_case


def setup(tmp_path, monkeypatch, choose=None, *, success=True):
    plan, stage, parent, state, _ = terminal_case()
    before = deepcopy((plan, stage, parent))
    calls = []
    robot = SimpleNamespace(state=lambda:deepcopy(state), steps=40, done=False)
    def observe():
        calls.append('observe')
        folder=tmp_path/'observations/current';folder.mkdir(parents=True, exist_ok=True)
        for cam in ('agentview', 'robot0_eye_in_hand'):
            Image.new('RGB', (512,512), (30,60,90)).save(folder/f'{cam}.png')
            (folder/f'{cam}.npz').write_bytes(b'depth-K-W unchanged fixture')
        return dict(source_step=40, observation_id='current'), []
    hub=SimpleNamespace(robot=robot, run=tmp_path, observe=observe, emit=lambda e:calls.append(('emit',e)),
        single_last_motion_failure={'original_parent':True},
        episode_state=SimpleNamespace(remember_route_failure=lambda v:calls.append(('T3',v))))
    grounder=SimpleNamespace(handoff={'task':'UNRELATED GLOBAL TASK', 'objects':[{'description':'UNRELATED OBJECT'}]})
    def execute(hub, grounder, child_plan, batch, *, frozen_binding):
        calls.append('execute')
        assert not hasattr(grounder,'experimental_step_provider')
        assert frozen_binding['selections']==stage['selections'][2:]
        assert frozen_binding['conditions']==stage['conditions'][2:]
        assert child_plan['steps']==plan['steps'][1:]
        assert frozen_binding['selections'][-1]['anchor']['kind']=='current_eef'
        assert 'position' not in frozen_binding['selections'][-1]
        assert frozen_binding['child_recovery']['internal_indices']==[]
        if success:
            return dict(source_step=40, commands_completed=True, steps=[])
        goal={'position':[.2,.2,.3], 'quaternion_xyzw':[0.,0.,0.,1.]}
        return dict(source_step=40, commands_completed=False, failed_step_index=1,
            steps=[dict(parameters=goal, result=dict(actions=3, converged=False,
                state=deepcopy(state), motion_progress={'recent_progress':False}))])
    monkeypatch.setattr(module,'execute_sketch',execute)
    artifacts=SimpleNamespace(begin_execution=lambda *a, **k:calls.append(('begin',deepcopy(a),deepcopy(k))),
        finish_execution=lambda r:calls.append(('finish',r)),
        interrupt_execution=lambda e:calls.append(('interrupt',str(e))))
    def select(req, folder, ids):
        calls.append('choose')
        assert ids==['C0'] and req['max_new_tokens']==160 and req['max_input_tokens']==11000
        assert 'UNRELATED GLOBAL TASK' not in req['prompt'] and 'UNRELATED OBJECT' not in req['prompt']
        focused=json.loads(req['prompt'].split('\n')[-1])
        assert len(focused['complete_original_steps'])==4
        assert 'actual_robot_state' not in focused and 'task' not in focused
        assert len(req['images'])==2
        for item in req['images']:
            assert Path(item['path']).suffix=='.jpg'
            with Image.open(item['path']) as image:assert image.size==(512,512) and image.format=='JPEG'
        root=folder.parent
        child=json.loads((root/'terminal-child-before-choice.json').read_text())
        assert child['stage']['child_recovery']['original_goal_converged'] is False
        assert child['stage']['child_recovery']['parent_failure_receipt']==parent
        assert not list(root.rglob('proposals'))
        if choose:return choose(req, folder, ids)
        return dict(decision='select', candidate_id='C0', reason='Current interaction sufficient', generation_attempted=True)
    coordinator=module.FocusedTerminalCoordinator(choose=select)
    args=dict(hub=hub,grounder=grounder,artifacts=artifacts,
        parent_plan=plan,parent_stage=stage,parent_receipt=parent,batch=2)
    return coordinator,args,calls,before,state


def test_selected_executes_only_original_suffix_preserving_parent_and_native_files(tmp_path,monkeypatch):
    co,args,calls,before,state=setup(tmp_path,monkeypatch)
    result=co(**args)
    assert result['receipt']['commands_completed']
    assert result['receipt']['focused_terminal_recovery']['original_numeric_goal_reached'] is False
    assert result['receipt']['focused_terminal_recovery']['semantic_status']=='model_proposal_only'
    assert calls[:2]==['observe','choose']
    assert [c for c in calls if isinstance(c,tuple) and c[0]=='begin']
    assert (args['parent_plan'],args['parent_stage'],args['parent_receipt'])==before
    summary=json.loads(next(tmp_path.rglob('summary.json')).read_text())
    assert summary['original_numeric_goal_reached'] is False
    assert summary['whole_task_success_certified'] is False
    assert summary['contact_or_grasp_certified'] is False
    assert summary['program_candidate_search'] is False
    assert summary['new_physical_steps']==0
    assert summary['review_requests']==1 and summary['generation_attempted'] is True and summary['model_calls']==1
    assert len(list(tmp_path.rglob('source-native/*.npz')))==2


@pytest.mark.parametrize('fault',['constraints','condition','close','no_suffix','success','nonmotion'])
def test_ineligible_zero_model_and_actions(tmp_path,monkeypatch,fault):
    co,args,calls,before,state=setup(tmp_path,monkeypatch)
    if fault=='constraints':
        args['parent_plan']['hard_constraints']=[{'custom':'needs A'}]
        args['parent_stage']['semantic_plan']=deepcopy(args['parent_plan'])
    if fault=='condition':args['parent_stage']['conditions'][2]={'kind':'previous_motion_converged'}
    if fault=='close':
        for action in (args['parent_plan']['steps'][1],args['parent_stage']['semantic_plan']['steps'][1],args['parent_stage']['plan']['steps'][2]):action['command']='close'
        args['parent_stage']['selections'][2]={'command':'close'}
    if fault=='no_suffix':
        for field in ('locations','selections','conditions','frozen_packets','cloud_views'):args['parent_stage'][field]=args['parent_stage'][field][:2]
        args['parent_stage']['plan']['steps']=args['parent_stage']['plan']['steps'][:2]
    if fault=='success':args['parent_receipt']['commands_completed']=True
    if fault=='nonmotion':args['parent_receipt']['steps'][-1]['recovery_failure']['failure_stage']='compile'
    assert co(**args) is None
    assert calls==[]
    assert json.loads(next(tmp_path.rglob('defer.json')).read_text())['model_calls']==0


@pytest.mark.parametrize('reply',[{'decision':'defer','reason':'unclear'},
    {'decision':'select','candidate_id':'C1','reason':'wrong ID'},
    {'decision':'select','candidate_id':'C0','reason':'edit','position':[1,2,3]},
    {'decision':'select','candidate_id':'C0','reason':''}, None])
def test_defer_and_invalid_reply_create_zero_actions(tmp_path,monkeypatch,reply):
    co,args,calls,_,_=setup(tmp_path,monkeypatch,lambda *a:reply)
    assert co(**args)is None and calls==['observe','choose']
    assert not list(tmp_path.rglob('receipt.json'))


@pytest.mark.parametrize('mutation',['state','parent','plan','stage','child_file','image','native','pid','request','provider'])
def test_post_choice_seals_reject_changes_without_dispatch(tmp_path,monkeypatch,mutation):
    def change(req,folder,ids):
        if mutation=='state':state['q'][0]+=.01
        if mutation=='parent':args['parent_receipt']['source_step']+=1
        if mutation=='plan':args['parent_plan']['subtask']='changed'
        if mutation=='stage':args['parent_stage']['selections'][-1]['offset_m'][0]+=.1
        if mutation=='child_file':(folder.parent/'terminal-child-before-choice.json').write_text('{}')
        if mutation=='image':Path(req['images'][0]['path']).write_bytes(b'changed')
        if mutation=='native':next((folder.parent/'stopped/source-native').glob('*.npz')).write_bytes(b'changed')
        if mutation=='pid':monkeypatch.setattr(module.os,'getpid',lambda:-123)
        if mutation=='request':req['prompt']='changed'
        if mutation=='provider':args['grounder'].experimental_step_provider=object()
        return dict(decision='select',candidate_id='C0',reason='reviewed',generation_attempted=True)
    co,args,calls,_,state=setup(tmp_path,monkeypatch,change)
    assert co(**args)is None and calls==['observe','choose']
    reason=json.loads(next(tmp_path.rglob('defer.json')).read_text())['reason']
    assert 'changed'in reason or 'provider'in reason


def test_existing_provider_rejects_before_observation_or_model(tmp_path,monkeypatch):
    co,args,calls,_,_=setup(tmp_path,monkeypatch)
    installed=object();args['grounder'].experimental_step_provider=installed
    assert co(**args)is None and calls==[]
    assert args['grounder'].experimental_step_provider is installed


def test_real_suffix_failure_returns_receipt_and_records_T3_target(tmp_path,monkeypatch):
    co,args,calls,before,_=setup(tmp_path,monkeypatch,success=False)
    result=co(**args)
    assert not result['receipt']['commands_completed']
    assert args['hub'].single_last_motion_failure['actual_motion']['actions']==3
    assert any(isinstance(c,tuple) and c[0]=='T3' for c in calls)
    assert (args['parent_plan'],args['parent_stage'],args['parent_receipt'])==before


def test_execution_exception_interrupts_and_propagates_without_parent_rewrite(tmp_path,monkeypatch):
    co,args,calls,before,_=setup(tmp_path,monkeypatch)
    def fail(*a,**k):raise RuntimeError('real execution error')
    monkeypatch.setattr(module,'execute_sketch',fail)
    with pytest.raises(RuntimeError,match='real execution'):co(**args)
    assert ('interrupt','real execution error')in calls
    assert (args['parent_plan'],args['parent_stage'],args['parent_receipt'])==before
    assert not hasattr(args['grounder'],'experimental_step_provider')


@pytest.mark.parametrize('flags',[['--focused-terminal-recovery','--direct-molmo'],
    ['--focused-terminal-recovery','--direct-compile-recovery']])
def test_launcher_conflicts_before_runtime_import_or_configure(monkeypatch,flags):
    import run_focused_task
    # Guard Python's import function even if an earlier CPU test imported runtime.
    import builtins
    original=builtins.__import__
    def guarded(name,*a,**k):
        if name=='sketchik':pytest.fail('Invalid flags imported task runtime')
        return original(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',guarded)
    monkeypatch.setattr(sys,'argv',['run_focused_task',*flags])
    with pytest.raises(SystemExit)as exc:run_focused_task.main()
    assert exc.value.code==2


@pytest.mark.parametrize('enabled',[False,True])
@pytest.mark.parametrize('bounded',[False,True])
def test_launcher_default_has_no_B_and_explicit_backend_after_preflight(monkeypatch,enabled,bounded):
    import run_focused_task
    from sketchik import runtime,task_trial,single_agent
    from contextlib import contextmanager
    events=[];backend=object();executor=object();hub=SimpleNamespace(executor=executor,emit=lambda e:None)
    def configure(*a,**k):events.append('preflight');return {}
    def factory(**kw):
        assert events==['preflight']
        assert kw['focused_terminal_recovery'] is True and kw['direct_molmo'] is False
        events.append('factory');return backend
    @contextmanager
    def measurement(actual,**kw):
        assert actual is executor
        events.append('bounded');yield
        events.append('bounded_exit')
    def original(*a,**kw):
        assert kw.get('experimental_recovery') is (backend if enabled else None)
        events.append('A')
    def main():runtime.configure(None,'unused');single_agent.run_single_agent(hub)
    monkeypatch.setattr(runtime,'configure',configure)
    monkeypatch.setattr(task_trial,'main',main)
    monkeypatch.setattr(single_agent,'run_single_agent',original)
    monkeypatch.setitem(sys.modules,'bounded_measurement',SimpleNamespace(bounded_measurement=measurement))
    argv=['run_focused_task']
    if enabled:argv+=['--focused-terminal-recovery','--worker','/unused']
    if bounded:argv+=['--bounded-measurement']
    monkeypatch.setattr(sys,'argv',argv)
    run_focused_task.main(backend_factory=factory)
    assert events==['preflight']+(['factory']if enabled else [])+(['bounded']if bounded else [])+['A']+(['bounded_exit']if bounded else [])
    assert runtime.configure is configure and single_agent.run_single_agent is original


def test_fresh_factory_uses_ID_decoder_and_requires_explicit_flag(tmp_path,monkeypatch):
    import importlib.util
    namespace=Path(module.__file__).resolve().parent.parent/'focused-terminal-live-v1'
    spec=importlib.util.spec_from_file_location('focused_fresh_bootstrap_contract',namespace/'fresh_bootstrap.py')
    fresh=importlib.util.module_from_spec(spec);spec.loader.exec_module(fresh)
    seen=[]
    class FileChoice:
        def __init__(self,status,*,decoder):
            assert decoder is None
            self.status=status
    def factory(**options):seen.append(options);return options
    monkeypatch.setitem(sys.modules,'file_choice',SimpleNamespace(FileChoice=FileChoice))
    monkeypatch.setattr(module,'FocusedTerminalCoordinator',factory)
    with pytest.raises(ValueError,match='explicit'):
        fresh.backend_factory(worker=tmp_path)
    output=fresh.backend_factory(worker=tmp_path,focused_terminal_recovery=True,direct_molmo=False,profile=None)
    assert len(seen)==1 and isinstance(output['choose'],FileChoice)
    output['choose'].status('test_contract',source_step=40)
    status=json.loads((tmp_path/'fresh-model-status.jsonl').read_text())
    assert status['source_step']==40 and status['phase']=='test_contract'


@pytest.mark.parametrize('attempted,expected',[(True,1),(False,0),('unknown','unknown')])
def test_request_count_is_separate_from_actual_model_generation(tmp_path,monkeypatch,attempted,expected):
    co,args,calls,_,_=setup(tmp_path,monkeypatch,lambda *a:dict(decision='defer',reason='Resource or review defer',generation_attempted=attempted))
    assert co(**args)is None
    result=json.loads(next(tmp_path.rglob('defer.json')).read_text())
    assert result['review_requests']==1 and result['generation_attempted']==attempted and result['model_calls']==expected


def test_prompt_prefix_matches_verified_focused_input_and_no_extra_public_cards(tmp_path,monkeypatch):
    prior=Path(module.__file__).resolve().parent.parent/'frozen-terminal-2655-v1/focused-v2/request.json'
    prompt=json.loads(prior.read_text())['prompt']
    assert module.INSTRUCTIONS==prompt[:prompt.index('{"original_subtask"')]
    co,args,calls,_,_=setup(tmp_path,monkeypatch)
    # Extra unrelated/current public cards never enter this minimal review.
    args['artifacts'].files=SimpleNamespace(entries={'hand.png':{'kind':'hand_geometry','source_step':40}})
    args['artifacts'].latest={'source_step':40,'geometry':{'robot_gripper_geometry':{'source_step':40,'extra':'DO NOT SEND'}}}
    assert co(**args)is not None
    req=json.loads(next(tmp_path.rglob('focused-request.json')).read_text())
    context=json.loads(req['prompt'].split('\n')[-1])
    assert set(context['current_measured_hand'])=={'step','position','quaternion_xyzw','gripper_command'}
    assert len(req['images'])==2 and 'DO NOT SEND' not in req['prompt']
    evidence=json.loads(next(tmp_path.rglob('current-images/evidence.json')).read_text())
    for conversion in evidence['conversions']:
        assert conversion['quality']==95 and conversion['subsampling']==0 and conversion['optimize'] is True
        assert conversion['resized'] is False and conversion['pillow_version']


def planner_record(parent, submission, *, source='model_submission', batch=1):
    return dict(batch=batch, status='finished', receipt=deepcopy(parent),
        model_submission=deepcopy(submission) if source=='model_submission' else None,
        program_submission=deepcopy(submission) if source=='program_submission' else None,
        request_bound_submission=deepcopy(submission) if source=='request_bound_submission' else {'visible_evidence':'bound-only wording'})


def test_original_planner_fields_are_verbatim_and_source_is_read_only():
    parent={'source_step':14,'commands_completed':False}
    submission=dict(visible_evidence='Original lower envelope and planned lift statement',
        intent={'declared':['original intent',None]}, preconditions=[{'relation':'claimed','raw':False}],
        held_object_id=None, held_pose_relation='unchanged',
        task='EXCLUDE GLOBAL TASK', objects=['EXCLUDE CATALOG'], other_field='EXCLUDE')
    record=planner_record(parent,submission)
    artifacts=SimpleNamespace(ledger={'batches':[record]})
    before=deepcopy((artifacts.ledger,parent))
    payload,provenance=module.parent_planner_context(artifacts,1,parent)
    assert payload['source']=='model_submission'
    assert payload['fields']=={key:submission[key]for key in module.PLANNER_DECLARATION_FIELDS}
    assert 'not new measured evidence or certification'in payload['scope']
    assert 'EXCLUDE'not in json.dumps(payload)
    assert provenance['parent_receipt_sha256']==record_digest(parent)
    assert provenance['ledger_tail_sha256']==record_digest(record)
    assert provenance['submission_sha256']==record_digest(submission)
    assert not any(key.endswith('sha256')for key in payload)
    payload['fields']['intent']['declared'].append('mutated output only')
    assert (artifacts.ledger,parent)==before


@pytest.mark.parametrize('source',['model_submission','program_submission','request_bound_submission'])
def test_planner_payload_identifies_actual_submission_source(source):
    parent={'source_step':14}
    record=planner_record(parent,{'visible_evidence':'Raw source declaration'},source=source)
    artifacts=SimpleNamespace(ledger={'batches':[record]})
    payload,private=module.parent_planner_context(artifacts,1,parent)
    assert payload['source']==private['source']==source
    assert payload['fields']['visible_evidence']=='Raw source declaration'
    assert all(payload['fields'][key]=='unknown'for key in module.PLANNER_DECLARATION_FIELDS if key!='visible_evidence')


@pytest.mark.parametrize('fault',['missing_ledger','empty','wrong_tail_batch','receipt_changed','not_accepted','no_fields'])
def test_only_current_accepted_parent_record_supplies_declarations_and_missing_is_unknown(fault):
    parent={'source_step':14}
    original=planner_record(parent,{'visible_evidence':'Original declaration'})
    artifacts=SimpleNamespace(ledger={'batches':[original]})
    if fault=='missing_ledger':del artifacts.ledger
    if fault=='empty':artifacts.ledger['batches']=[]
    if fault=='wrong_tail_batch':artifacts.ledger['batches'].append(planner_record(parent,{'visible_evidence':'WRONG'},batch=2))
    if fault=='receipt_changed':original['receipt']['source_step']=15
    if fault=='not_accepted':original['status']='started'
    if fault=='no_fields':original['model_submission']={'unrelated':'EXCLUDE'}
    before=deepcopy(vars(artifacts))
    payload,private=module.parent_planner_context(artifacts,1,parent)
    assert set(payload['fields'].values())=={'unknown'}
    assert vars(artifacts)==before
    if fault!='no_fields':assert payload['source']=='unknown'
    # Never search the older matching batch when the latest batch differs.
    assert 'WRONG'not in json.dumps(payload)


@pytest.mark.parametrize('mutation',['submission','record_batch','record_receipt','append_record'])
def test_waiting_planner_source_record_change_rejects_dispatch(tmp_path,monkeypatch,mutation):
    def mutate(req,folder,ids):
        context=json.loads(req['prompt'].split('\n')[-1])
        assert context['original_planner_declarations']['fields']['visible_evidence']=='Original current interaction declaration'
        assert context['original_planner_declarations']['source']=='model_submission'
        if mutation=='submission':record['model_submission']['visible_evidence']='changed while waiting'
        if mutation=='record_batch':record['batch']=2
        if mutation=='record_receipt':record['receipt']['source_step']+=1
        if mutation=='append_record':args['artifacts'].ledger['batches'].append(deepcopy(record))
        # Identical last-record replacement is harmless; make appended source differ.
        if mutation=='append_record':args['artifacts'].ledger['batches'][-1]['request_turn']=999
        return dict(decision='select',candidate_id='C0',reason='reviewed',generation_attempted=True)
    co,args,calls,before,state=setup(tmp_path,monkeypatch,mutate)
    record=planner_record(args['parent_receipt'],{'visible_evidence':'Original current interaction declaration'})
    args['artifacts'].ledger={'batches':[record]}
    assert co(**args)is None and calls==['observe','choose']
    rejected=json.loads(next(tmp_path.rglob('defer.json')).read_text())
    assert 'planner-record'in rejected['reason']
    assert (args['parent_plan'],args['parent_stage'],args['parent_receipt'])==before


@pytest.mark.parametrize('field',['original_planner_declarations',*module.PLANNER_DECLARATION_FIELDS])
def test_model_reply_cannot_create_or_change_planner_declarations(tmp_path,monkeypatch,field):
    response=dict(decision='select',candidate_id='C0',reason='attempted edit',generation_attempted=True)
    response[field]='invented explanation'
    co,args,calls,_,_=setup(tmp_path,monkeypatch,lambda *a:response)
    assert co(**args)is None and calls==['observe','choose']


def test_planner_field_missing_does_not_add_an_eligibility_or_execution_gate(tmp_path,monkeypatch):
    co,args,calls,before,_=setup(tmp_path,monkeypatch)
    args['artifacts'].ledger={'batches':[planner_record(args['parent_receipt'],{})]}
    original=deepcopy(args['artifacts'].ledger)
    result=co(**args)
    assert result['receipt']['commands_completed']
    assert args['artifacts'].ledger==original
    payload=json.loads(next(tmp_path.rglob('focused-context.json')).read_text())['original_planner_declarations']
    assert payload['source']=='model_submission' and set(payload['fields'].values())=={'unknown'}
    assert (args['parent_plan'],args['parent_stage'],args['parent_receipt'])==before
