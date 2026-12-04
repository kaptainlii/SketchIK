"""Durable remote request / local worker bridge. Never selects a constant ID."""
from pathlib import Path
import os,time,json,hashlib,shutil
from sketchik.motion_record import record_digest

def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


class FileChoice:
    def __init__(self,status,*,decoder=None):self.status=status;self.decoder=decoder
    def __call__(self,request,folder,candidate_ids):
        folder=Path(folder)
        # Both dispatched failures and zero-dispatch compile rejections carry
        # the actual entrance state. Only the former has an actual_stop.
        context=json.loads((folder.parent/'context.json').read_text())
        source_step=context['actual_robot_state']['step']
        if type(source_step)is not int or source_step<0:
            raise ValueError('Expected an actual measured source step')
        if 'actual_stop'in context and context['actual_stop']['source_step']!=source_step:
            raise ValueError('Actual stop and robot state source steps differ')
        folder.mkdir(exist_ok=False);waiting=folder/'waiting-model';waiting.mkdir();images=[]
        write(waiting/'request.json',request)
        for i,row in enumerate(request['images']):
            source=Path(row['path']);target=waiting/f'image-{i}.png';shutil.copy2(source,target)
            images.append(dict(original_path=str(source),bridge_file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),label=row['label']))
        identity=record_digest(dict(request=request,candidate_ids=list(candidate_ids),pid=os.getpid()))
        write(waiting/'handle.json',dict(job_id=identity,pid=os.getpid(),request_sha256=record_digest(request),request_file_sha256=hashlib.sha256((waiting/'request.json').read_bytes()).hexdigest(),candidate_ids=list(candidate_ids),images=images,reply_contract='Write raw local-worker reply wrapper unchanged to reply.json; bridge-confirmation.json binds job_id and request_sha256; no resubmission or fixed-ID substitute'))
        self.status('waiting_model_file_bridge',waiting_path=str(waiting),job_id=identity,source_step=source_step)
        while not(waiting/'reply.json').is_file()or not(waiting/'bridge-confirmation.json').is_file():time.sleep(.2)
        confirmation=json.loads((waiting/'bridge-confirmation.json').read_text());assert confirmation['job_id']==identity and confirmation['request_sha256']==record_digest(request)
        for row in images:assert hashlib.sha256((waiting/row['bridge_file']).read_bytes()).hexdigest()==row['sha256']
        raw_reply=(waiting/'reply.json').read_bytes();(folder/'reply.json').write_bytes(raw_reply);reply=json.loads(raw_reply)
        if reply.get('model_generation_attempted')is False:return dict(decision='defer',reason='Local worker preflight; no generation',generation_attempted=False)
        if 'text'not in reply or reply.get('nan_in_generation_scores'):return dict(decision='defer',reason='Completed local-worker model error',generation_attempted=True)
        try:
            decoded=self.decoder(reply['text'])if self.decoder else json.loads(reply['text']);assert isinstance(decoded,dict)
            keys={'decision','candidate_id','reason'}if decoded.get('decision')=='select'else{'decision','reason'}
            if not self.decoder and(set(decoded)!=keys or decoded.get('decision')not in['select','defer']or not isinstance(decoded.get('reason'),str)or not decoded['reason'].strip()):raise ValueError('Invalid ID/defer reply shape')
            if not self.decoder and decoded['decision']=='select'and decoded['candidate_id']not in candidate_ids:raise ValueError('ID outside sealed pool')
        except(Exception)as exc:return dict(decision='defer',reason='Invalid completed local reply: '+str(exc),generation_attempted=True)
        result={**decoded,'generation_attempted':True,'request_sha256':record_digest(request),'input_tokens':reply.get('input_tokens'),'generation_s':reply.get('seconds'),'bridge_job_id':identity}
        write(folder/'choice.json',result);self.status('model_file_bridge_completed',candidate_id=result.get('candidate_id'),decision=result['decision'])
        return result
