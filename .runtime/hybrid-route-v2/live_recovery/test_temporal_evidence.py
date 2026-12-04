from copy import deepcopy
import json
from pathlib import Path

from temporal_evidence import collect,append_public_hand
from sketchik.public_files import PublicFiles
import pytest
from test_child_stage import example


def fixture(tmp_path):
    _,_,receipt,state,_=example()
    receipt['steps'][-1]['result']['tracking']={'source_step_start':10}
    stopped=tmp_path/'stopped/source-native';stopped.mkdir(parents=True)
    for camera in ('agentview','robot0_eye_in_hand'):
        (stopped/f'{camera}.png').write_bytes(b'current')
    def observation(name,step,content):
        folder=tmp_path/'observations'/name;folder.mkdir(parents=True)
        before=deepcopy(state);before['step']=step;before['position'][2]-=.01
        (folder/'observation.json').write_text(json.dumps(dict(observation_id=name,source_step=step,state=before)))
        for camera in ('agentview','robot0_eye_in_hand'):
            (folder/f'{camera}.png').write_bytes(content)
    return receipt,state,observation


def test_exact_entry_and_stop_images_reused_without_future_frame(tmp_path):
    receipt,state,observation=fixture(tmp_path)
    observation('before',10,b'before');observation('later',41,b'future')
    original=deepcopy((receipt,state))
    events=[dict(event='articulated_surface_alignment_measured',source_step=40,evidence={'observed':True}),
            dict(event='articulated_surface_alignment_measured',source_step=41,evidence={'future':True}),
            dict(event='evaluation',source_step=40,official_success=True)]
    (tmp_path/'events.jsonl').write_text('\n'.join(json.dumps(e)for e in events))
    evidence,images=collect(tmp_path,receipt,state,tmp_path/'stopped',tmp_path/'out')
    assert (receipt,state)==original
    assert evidence['before_status']=='exact_failed_motion_entry'
    assert len(images)==4 and all(Path(i['path']).read_bytes()!=b'future'for i in images)
    assert evidence['existing_surface_relations']==[dict(observation_id=None,source_step=40,evidence={'observed':True})]
    assert 'official_success'not in json.dumps(evidence)


def test_missing_or_ambiguous_entry_stays_unknown(tmp_path):
    receipt,state,observation=fixture(tmp_path)
    evidence,images=collect(tmp_path,receipt,state,tmp_path/'stopped',tmp_path/'missing')
    assert evidence['before_status']=='entry_observation_not_saved'and len(images)==2
    observation('one',10,b'one');observation('two',10,b'two')
    evidence,images=collect(tmp_path,receipt,state,tmp_path/'stopped',tmp_path/'ambiguous')
    assert evidence['before_status']=='ambiguous_multiple_observations'and len(images)==2


def test_reuses_only_same_stop_registered_hand_card_without_rendering(tmp_path):
    files=PublicFiles(tmp_path/'public');picture=tmp_path/'card.png';picture.write_bytes(b'existing geometry plot')
    files.publish('hand/old.png',source=picture,metadata={'kind':'hand_geometry','source_step':39})
    files.publish('hand/current.png',source=picture,metadata={'kind':'hand_geometry','source_step':40})
    out=tmp_path/'out';out.mkdir();evidence={'image_sha256':{}};images=[]
    append_public_hand(evidence,images,files,{'step':40},out)
    assert len(images)==1 and Path(images[0]['path']).read_bytes()==picture.read_bytes()
    assert evidence['hand_card_public_path']=='hand/current.png'
    assert 'Not RGB'in images[0]['label']and evidence['hand_card_status']=='existing_same_stop_public_card'
    assert evidence['image_sha256'][images[0]['path']]==evidence['hand_card_sha256']


def test_changed_public_hand_card_cannot_be_silently_shown(tmp_path):
    files=PublicFiles(tmp_path/'public');picture=tmp_path/'card.png';picture.write_bytes(b'original')
    files.publish('hand/current.png',source=picture,metadata={'kind':'hand_geometry','source_step':40})
    files.path('hand/current.png').write_bytes(b'changed');out=tmp_path/'out';out.mkdir()
    with pytest.raises(ValueError,match='hash changed'):
        append_public_hand({'image_sha256':{}},[],files,{'step':40},out)
