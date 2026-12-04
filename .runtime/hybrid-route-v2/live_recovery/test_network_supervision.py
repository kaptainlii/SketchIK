import json
from network_supervision import NetworkSupervisor


def checkpoint(run,**changes):
    folder=run/'request_recovery';folder.mkdir(parents=True,exist_ok=True)
    value={'status':'waiting_for_operator','transport_failure':True,'http_status':None,
        'run':str(run.resolve()),'pause_id':'pause_0001','nonce':'same-live-request',**changes}
    (folder/'state.json').write_text(json.dumps(value))


def test_only_authorized_transport_pauses_resume_once_for_both_roles(tmp_path):
    calls=[];checkpoint(tmp_path);child=tmp_path/'recovery_B/client_001';checkpoint(child)
    supervisor=NetworkSupervisor(tmp_path,tmp_path/'unused',health=lambda:True,
        resume=lambda run,action:calls.append((run,action))or{'command':action})
    supervisor.tick();assert len(calls)==2
    supervisor.last_check=0;supervisor.tick();assert len(calls)==2


def test_quota_authentication_dead_process_and_unhealthy_network_never_start_a_new_run(tmp_path):
    calls=[];checkpoint(tmp_path,http_status=403,transport_failure=False)
    supervisor=NetworkSupervisor(tmp_path,tmp_path/'unused',health=lambda:True,
        resume=lambda *args:calls.append(args))
    supervisor.tick();assert not calls
    checkpoint(tmp_path);supervisor.health=lambda:False
    supervisor.tick();assert not calls
    supervisor.last_check=0;supervisor.health=lambda:True
    def dead(*args):raise ProcessLookupError('original process ended')
    supervisor.resume=dead;supervisor.tick();assert not calls
