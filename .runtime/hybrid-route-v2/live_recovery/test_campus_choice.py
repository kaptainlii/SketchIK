from copy import deepcopy
from types import SimpleNamespace
import json
from pathlib import Path
import pytest
from campus_choice import CampusChoice
from direct_recovery import decode


def setup(tmp_path,arguments,decoder=None,mutate=None):
    image=tmp_path/'current.png';image.write_bytes(b'\x89PNG fixture')
    calls=[]
    def complete(messages,tools):
        calls.append((messages,tools))
        if mutate:mutate(image)
        return {'message':{'tool_calls':[{'function':{'name':'record_recovery','arguments':arguments}}]},'usage':{'total_tokens':4}}
    client=SimpleNamespace(model='gpt-4o',complete=complete)
    choice=CampusChoice(client=client,decoder=decoder)
    request={'prompt':'Review only this original request','images':[{'path':str(image),'label':'CURRENT'}]}
    return choice,request,calls


def test_route_choice_uses_native_tool_and_same_candidate_contract(tmp_path):
    choice,req,calls=setup(tmp_path,'{"decision":"select","candidate_id":"R0","reason":"evidence"}')
    result=choice(req,tmp_path/'result',['R0'])
    assert result['decision']=='select'and result['model']=='gpt-4o'and result['provider']=='campus'
    assert len(calls)==1 and calls[0][1][0]['function']['name']=='record_recovery'
    assert json.loads((tmp_path/'result/reply.json').read_text())['text']=='{"decision":"select","candidate_id":"R0","reason":"evidence"}'
    assert not (tmp_path/'result/worker').exists()
    schema=calls[0][1][0]['function']['parameters']
    assert set(schema['properties'])=={'decision','reason','candidate_id'}
    assert schema['additionalProperties']is False
    from jsonschema import Draft202012Validator
    valid=Draft202012Validator(schema)
    valid.validate({'decision':'select','candidate_id':'R0','reason':'observed'})
    valid.validate({'decision':'defer','reason':'unknown'})
    assert not valid.is_valid({'decision':'select','reason':'missing ID'})
    assert not valid.is_valid({'decision':'select','candidate_id':'R0','reason':'x','effect':'sufficient'})


def test_direct_move_revision_retains_existing_decoder_and_exact_raw_arguments(tmp_path):
    raw='{"decision":"revise","reason":"preserve contact","edits":[{"original_expanded_index":1,"offset_delta_m":[0,0,0.01],"orientation":"preserve","via":[]}]}'
    choice,req,calls=setup(tmp_path,raw,decode)
    result=choice(req,tmp_path/'result',[])
    assert result['decision']=='revise'and result['edits'][0]['offset_delta_m']==[0,0,.01]
    assert json.loads((tmp_path/'result/reply.json').read_text())['text']==raw


@pytest.mark.parametrize('raw',['{"decision":"select","candidate_id":"BAD","reason":"x"}',
    '{"decision":"select","candidate_id":"R0","reason":"x","extra":true}',
    '{"decision":"select","candidate_id":"R0","reason":""}'])
def test_completed_invalid_reply_is_rejected_without_repair_or_second_call(tmp_path,raw):
    choice,req,calls=setup(tmp_path,raw);r=choice(req,tmp_path/'result',['R0'])
    assert r['decision']=='defer'and r['generation_attempted']is True and len(calls)==1
    assert r['usage']=={'total_tokens':4}


def test_changed_image_has_no_dispatch_authority(tmp_path):
    choice,req,calls=setup(tmp_path,'{"decision":"select","candidate_id":"R0","reason":"x"}',mutate=lambda p:p.write_bytes(b'changed'))
    result=choice(req,tmp_path/'result',['R0']);assert result['decision']=='defer'and len(calls)==1


def test_effect_judgment_preserves_effect_decoder_without_fabricating_numeric_success(tmp_path):
    def decode_effect(raw):
        value=json.loads(raw);assert set(value)=={'effect','reason'};return value
    choice,req,calls=setup(tmp_path,'{"effect":"sufficient","reason":"next event appropriate"}',decode_effect)
    result=choice(req,tmp_path/'result',[])
    assert result['effect']=='sufficient'and 'converged'not in result and len(calls)==1


def test_bound_network_failure_waits_on_existing_request_but_http_error_does_not(tmp_path,monkeypatch):
    from sketchik.agent import ProviderError
    from sketchik.request_recovery import RequestRecovery
    seen=[]
    monkeypatch.setattr(RequestRecovery,'wait_for_resume',lambda self,e,m,t:seen.append((str(e),m,t)))
    client=SimpleNamespace(model='gpt-4o')
    choice=CampusChoice(client=client)
    hub=SimpleNamespace(run=tmp_path,robot=SimpleNamespace(state=lambda:{'step':9}),emit=lambda e:None)
    choice.bind_robot(hub);messages=[{'role':'user','content':'same input'}];tools=[]
    client.request_pause_handler(ProviderError('Provider transport/JSON failure (TimeoutError); no automatic retry'),messages,tools)
    assert len(seen)==1 and seen[0][1]is messages
    with pytest.raises(ProviderError):client.request_pause_handler(ProviderError('Provider HTTP 403; no automatic retry'),messages,tools)
    with pytest.raises(ProviderError):client.request_pause_handler(ProviderError('Provider transport/JSON failure (JSONDecodeError); no automatic retry'),messages,tools)
    assert len(seen)==1
