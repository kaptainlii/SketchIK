"""One durable local GPU request. No resubmission, API or robot actions."""
from pathlib import Path
import hashlib
import json
import os
import time
from sketchik.motion_record import record_digest


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


class LocalChoice:
    def __init__(self, worker, *, wait_s=60., decoder=None):
        self.worker = Path(worker).resolve()
        self.wait_s = wait_s
        self.decoder = decoder

    def __call__(self, request, folder, candidate_ids):
        folder = Path(folder); folder.mkdir(exist_ok=False)
        try:
            status = json.loads((self.worker/'status.json').read_text())
            os.kill(status['pid'], 0)
            if status.get('status') != 'ready' or status.get('devices') != ['cuda:0']:
                raise ValueError('Explicit local GPU worker is not ready')
            if any(not (p.parent/'reply.json').exists() for p in self.worker.glob('job-*/request.json')):
                raise ValueError('Local worker has a pending request; do not overwrite or duplicate it')
        except (OSError,ValueError,KeyError) as exc:
            result=dict(decision='defer',reason=str(exc),generation_attempted=False)
            write(folder/'choice.json',result)
            return result
        write(folder/'request.json', request)
        image_hashes = {i['path']:hashlib.sha256(Path(i['path']).read_bytes()).hexdigest()
            for i in request['images']}
        # The job name includes this unique run directory; no existing job is reused.
        job = self.worker/('job-live-'+hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:24])
        job.mkdir(exist_ok=False)
        write(folder/'registration.json', dict(worker_pid=status['pid'], worker_job=str(job),
            request_sha256=record_digest(request), image_sha256=image_hashes,
            candidate_ids=list(candidate_ids), robot_actions=0))
        (job/'request.tmp').write_bytes((folder/'request.json').read_bytes())
        (job/'request.tmp').rename(job/'request.json')
        deadline = time.monotonic()+self.wait_s
        while not (job/'reply.json').exists():
            try:
                os.kill(status['pid'], 0)
            except ProcessLookupError:
                result=dict(decision='defer',reason='Original local worker terminated; request not resubmitted',
                    generation_attempted='unknown',worker_job=str(job))
                write(folder/'choice.json',result)
                return result
            if time.monotonic() >= deadline:
                # Keep this same robot/process/request alive. An observation
                # deadline is not model completion, failure, or a retry license.
                write(folder/'pending.json', dict(worker_job=str(job), resubmit=False))
                deadline = time.monotonic()+self.wait_s
            time.sleep(.2)
        raw_reply = (job/'reply.json').read_bytes()
        (folder/'reply.json').write_bytes(raw_reply)
        reply = json.loads(raw_reply)
        if reply.get('model_generation_attempted') is False:
            return dict(decision='defer', reason='Resource preflight rejected; no generation', generation_attempted=False)
        if 'text' not in reply or reply.get('nan_in_generation_scores'):
            return dict(decision='defer', reason='Local model error', generation_attempted=True)
        try:
            decoded = self.decoder(reply['text']) if self.decoder else json.loads(reply['text'])
            if self.decoder:
                pass  # The explicit experiment decoder validates its own reply contract.
            elif not isinstance(decoded,dict) or decoded.get('decision') not in ('select','defer'):
                raise ValueError('Invalid local model response')
            keys={'decision','reason','candidate_id'} if decoded['decision']=='select' else {'decision','reason'}
            if not self.decoder and set(decoded)!=keys:
                raise ValueError('Expected an ID-only selection or defer, without additional fields')
            if not isinstance(decoded.get('reason'),str) or not decoded['reason'].strip():
                raise ValueError('Missing local model reason')
            if not self.decoder and decoded['decision']=='select' and decoded.get('candidate_id') not in candidate_ids:
                raise ValueError('Local model selected an unknown candidate')
        except (ValueError,TypeError) as exc:
            result=dict(decision='defer',reason='Invalid completed local reply: '+str(exc),
                generation_attempted=True,input_tokens=reply.get('input_tokens'),
                generation_s=reply.get('seconds'),worker_job=str(job))
            write(folder/'choice.json',result)
            return result
        for path, digest in image_hashes.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
                raise ValueError('Shown image changed during selection')
        result={**decoded, 'input_tokens':reply.get('input_tokens'),
            'generation_s':reply.get('seconds'), 'generation_attempted':True,
            'request_sha256':record_digest(request), 'worker_job':str(job)}
        write(folder/'choice.json', result)
        return result
