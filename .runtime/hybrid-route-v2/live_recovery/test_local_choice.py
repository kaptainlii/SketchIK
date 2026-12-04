"""Test the durable local job protocol with files and a fake worker tick."""
from pathlib import Path
import json
import os

import pytest

from local_choice import LocalChoice, write
from sketchik.motion_record import record_digest


@pytest.fixture
def setup(tmp_path):
    worker = tmp_path/'worker'
    worker.mkdir()
    write(worker/'status.json', dict(pid=os.getpid(), status='ready', devices=['cuda:0']))
    picture = tmp_path/'image.png'
    picture.write_bytes(b'transport fixture')
    req = dict(prompt='select an ID', images=[dict(path=str(picture), label='stop')])
    return worker, req, tmp_path/'model'


def fake_reply(monkeypatch, worker, reply):
    def tick(_):
        jobs = list(worker.glob('job-*/request.json'))
        assert len(jobs) == 1
        assert not jobs[0].with_name('request.tmp').exists()
        write(jobs[0].with_name('reply.json'), reply)
    monkeypatch.setattr('local_choice.time.sleep', tick)


def test_one_published_job_and_registration_per_decision(setup, monkeypatch):
    worker, req, out = setup
    fake_reply(monkeypatch, worker, dict(text=json.dumps(dict(decision='select',
               candidate_id='C1', reason='original intent')), seconds=.1))
    choose = LocalChoice(worker)
    result = choose(req, out, ['C1'])
    reg = json.loads((out/'registration.json').read_text())
    assert result['candidate_id'] == 'C1' and result['generation_attempted']
    assert result['request_sha256'] == reg['request_sha256'] == record_digest(req)
    assert Path(reg['worker_job'], 'request.json').read_bytes() == (out/'request.json').read_bytes()
    with pytest.raises(FileExistsError):
        choose(req, out, ['C1'])
    assert len(list(worker.glob('job-*/request.json'))) == 1


@pytest.mark.parametrize('ending', [b'', b'\n'])
def test_worker_wrapper_bytes_are_copied_without_reserialization(setup, monkeypatch, ending):
    worker, req, out = setup
    raw = json.dumps({'text': json.dumps({'decision': 'defer', 'reason': '证据不够'},
        ensure_ascii=False), 'seconds': .1}, ensure_ascii=False, separators=(',', ':')).encode() + ending
    def tick(_):
        jobs = list(worker.glob('job-*/request.json'))
        assert len(jobs) == 1
        jobs[0].with_name('reply.json').write_bytes(raw)
    monkeypatch.setattr('local_choice.time.sleep', tick)
    result = LocalChoice(worker)(req, out, [])
    assert result['decision'] == 'defer'
    assert (out/'reply.json').read_bytes() == raw
    assert Path(result['worker_job'], 'reply.json').read_bytes() == raw


def test_pending_handle_is_preserved_and_never_reposted(setup, monkeypatch):
    worker, req, out = setup
    choose = LocalChoice(worker, wait_s=0)
    def tick(_):
        pending = json.loads((out/'pending.json').read_text())
        job = Path(pending['worker_job'])
        assert pending['resubmit'] is False and (job/'request.json').is_file()
        busy = choose(req, out.parent/'another', ['C1'])
        assert busy['decision'] == 'defer' and busy['generation_attempted'] is False
        write(job/'reply.json', {'text': json.dumps(dict(decision='defer', reason='fixture'))})
    monkeypatch.setattr('local_choice.time.sleep', tick)
    result = choose(req, out, ['C1'])
    assert result['worker_job'] == json.loads((out/'registration.json').read_text())['worker_job']
    assert result['decision'] == 'defer' and result['generation_attempted']
    assert len(list(worker.glob('job-*/request.json'))) == 1


def test_worker_dies_after_single_submission(setup, monkeypatch):
    worker, req, out = setup
    calls = []
    def alive(pid, signal):
        calls.append(pid)
        if len(calls) > 1:
            raise ProcessLookupError()
    monkeypatch.setattr('local_choice.os.kill', alive)
    result = LocalChoice(worker)(req, out, ['C1'])
    assert result['decision'] == 'defer' and result['generation_attempted'] == 'unknown'
    assert Path(result['worker_job'], 'request.json').is_file()
    assert calls == [os.getpid(), os.getpid()] and len(list(worker.glob('job-*'))) == 1


def test_resource_preflight_reply_does_not_count_as_generation(setup, monkeypatch):
    worker, req, out = setup
    fake_reply(monkeypatch, worker, {'model_generation_attempted': False, 'text': ''})
    result = LocalChoice(worker)(req, out, ['C1'])
    assert result['decision'] == 'defer' and result['generation_attempted'] is False
    assert (out/'reply.json').exists() and (out/'registration.json').exists()


def test_explicit_direct_decoder_preserves_one_raw_revision_without_route_selection(setup,monkeypatch):
    from direct_recovery import decode
    worker,req,out=setup
    revision=dict(decision='revise',reason='preserve original object interaction',edits=[dict(
        original_expanded_index=1,offset_delta_m=[0,0,0],orientation='preserve')])
    raw=json.dumps(revision);fake_reply(monkeypatch,worker,dict(text=raw,seconds=.2))
    result=LocalChoice(worker,decoder=decode)(req,out,[])
    assert result['edits']==revision['edits']and result['decision']=='revise'
    assert json.loads((out/'reply.json').read_text())['text']==raw
    assert len(list(worker.glob('job-*/request.json')))==1


@pytest.mark.parametrize('reply', [
    {'decision':'select','candidate_id':'unknown','reason':'fixture'},
    {'decision':'defer','candidate_id':'C1','reason':'ambiguous'},
    {'decision':'select','candidate_id':'C1','reason':'fixture','new_pose':[1,2,3]}])
def test_malformed_reply_never_authorizes_a_candidate(setup, monkeypatch, reply):
    worker, req, out = setup
    fake_reply(monkeypatch, worker, {'text': json.dumps(reply)})
    result = LocalChoice(worker)(req, out, ['C1'])
    assert result['decision'] == 'defer' and 'candidate_id' not in result
    assert result['generation_attempted'] is True
    assert json.loads((out/'reply.json').read_text())['text'] == json.dumps(reply)
