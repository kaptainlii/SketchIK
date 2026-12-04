"""Human-authorized live-request supervisor; never recreate a simulator/session."""
from pathlib import Path
import json,time,urllib.request
from sketchik.agent import load_settings
from sketchik.request_recovery import submit_command


def ready_pause(path):
    state=json.loads(Path(path).read_text())
    return (state if state.get('status')=='waiting_for_operator'
        and state.get('transport_failure')is True and state.get('http_status')is None else None)


class NetworkSupervisor:
    def __init__(self,run,settings_path,*,health=None,resume=submit_command):
        self.run=Path(run);self.settings_path=Path(settings_path)
        self.health=health or self._health;self.resume=resume;self.last_check=0.;self.handled=set()

    def _health(self):
        settings=load_settings(self.settings_path)
        base=settings['SKETCHIK_BASE_URL']
        if not base.startswith('https://aigc-api.hkust-gz.edu.cn/'):
            raise ValueError('Authorized supervisor is restricted to the campus provider')
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({
            'http':'http://127.0.0.1:18771','https':'http://127.0.0.1:18771'}))
        request=urllib.request.Request(base.rstrip('/')+'/models',headers={
            'Authorization':'Bearer '+settings['SKETCHIK_API_KEY']})
        with opener.open(request,timeout=5)as reply:return reply.status==200

    def tick(self):
        paths=[self.run/'request_recovery/state.json',*self.run.glob('recovery_B/client_*/request_recovery/state.json')]
        waiting=[]
        for path in paths:
            if not path.exists():continue
            try:state=ready_pause(path)
            except (OSError,ValueError):continue
            if state is not None and (Path(state.get('run','')).resolve()!=path.parent.parent.resolve()
                    or not all(isinstance(state.get(k),str)for k in ('run','pause_id','nonce'))):
                continue
            if state is not None and (state['run'],state['pause_id'],state['nonce'])not in self.handled:
                waiting.append(state)
        if not waiting or time.monotonic()-self.last_check<15:return
        self.last_check=time.monotonic();began=time.perf_counter()
        try:healthy=self.health();error=None
        except Exception as exc:healthy=False;error=type(exc).__name__
        record={'checked_at_unix':time.time(),'health_wall_s':time.perf_counter()-began,
            'health_ok':bool(healthy),'error_type':error,'supervision_authorized_by_human':True,'decisions':[]}
        if healthy:
            for state in waiting:
                try:
                    result=self.resume(Path(state['run']),'resume')
                    self.handled.add((state['run'],state['pause_id'],state['nonce']))
                    record['decisions'].append(result)
                except Exception as exc:record['decisions'].append({'error_type':type(exc).__name__})
        with (self.run/'network_supervision.jsonl').open('a')as stream:
            stream.write(json.dumps(record)+'\n')
