"""Drop-in recovery judgment over campus native Responses tools; no robot actions."""
from pathlib import Path
import base64,hashlib,json,time,urllib.request
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from sketchik.agent import ChatClient,load_settings
from sketchik.motion_record import record_digest
from local_choice import write


class CampusChoice:
    def __init__(self,worker=None,*,model='gpt-4o',settings_path=None,decoder=None,client=None,**unused):
        self.decoder=decoder
        if client is None:
            settings=load_settings(Path(settings_path or '/media/wsqlab/more/kaptainiii/projects/SketchIK/.runtime/hkust-aigc.env'))
            base=settings['SKETCHIK_BASE_URL']
            if not base.startswith('https://aigc-api.hkust-gz.edu.cn/'):
                raise ValueError('Campus recovery credentials cannot be sent to another host')
            self.client=ChatClient(base,model,settings['SKETCHIK_API_KEY'],None,timeout=60,
                max_tokens=2048,api_format='responses',image_jpeg_quality=95)
            self.client.opener=urllib.request.build_opener(urllib.request.ProxyHandler({
                'http':'http://127.0.0.1:18771','https':'http://127.0.0.1:18771'}))
        else:self.client=client
        self.model=getattr(self.client,'model',model)

    def bind_robot(self,hub):
        """Keep the original live B request/robot on transport loss, like A."""
        from sketchik.request_recovery import RequestRecovery
        if getattr(self,'bound_hub',None)is hub:return
        if getattr(self,'bound_hub',None)is not None:raise ValueError('Recovery client belongs to another live robot')
        self.bound_hub=hub
        recoveries=getattr(hub,'model_request_recoveries',[])
        folder=hub.run/'recovery_B'/f'client_{len(recoveries)+1:03d}';folder.mkdir(parents=True,exist_ok=True)
        self.request_recovery=RequestRecovery(folder,self.client,hub.robot.state,hub.emit)
        hub.model_request_recoveries=[*recoveries,self.request_recovery]
        def pause(error,messages,tools):
            text=str(error)
            network=('transport/JSON failure'in text and 'JSONDecodeError'not in text)
            if not network:raise error
            return self.request_recovery.wait_for_resume(error,messages,tools)
        self.client.request_pause_handler=pause

    def __call__(self,request,folder,candidate_ids):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        write(folder/'request.json',request)
        properties={'decision':{'type':'string'},'reason':{'type':'string'},
            'effect':{'type':'string','enum':['sufficient','incomplete','unknown']},
            'mode':{'type':'string'},'candidate_id':{'type':'string'},
            'edits':{'type':'array','items':{'type':'object'}},
            'delta_xyz_m':{'type':'array','items':{'type':'number'}}}
        if candidate_ids:properties['candidate_id']['enum']=list(candidate_ids)
        parameters={'type':'object','properties':properties,'required':['reason'],'additionalProperties':True}
        if self.decoder is None:
            # The tool must advertise the SAME contract the ID decoder accepts.
            # C0 is an ID choice too; never invite an extra effect/mode field.
            parameters={'type':'object','properties':{
                'decision':{'type':'string','enum':['select','defer']if candidate_ids else['defer']},
                'reason':{'type':'string','minLength':1}},
                'required':['decision','reason'],'additionalProperties':False}
            if candidate_ids:
                parameters['properties']['candidate_id']={'type':'string','enum':list(candidate_ids)}
                parameters['oneOf']=[{'properties':{'decision':{'const':'select'}},'required':['candidate_id']},
                    {'properties':{'decision':{'const':'defer'}},'not':{'required':['candidate_id']}}]
        tools=[{'type':'function','function':{'name':'record_recovery','description':'Return the recovery judgment specified by the request. No robot action.',
            'parameters':parameters}}]
        prompt=request['prompt']+'\nReturn your specified response using the record_recovery native tool. Preserve the requested fields; do not execute actions.'
        content=[{'type':'text','text':prompt}];hashes={}
        for item in request['images']:
            path=Path(item['path']);data=path.read_bytes();hashes[str(path)]=hashlib.sha256(data).hexdigest()
            mime='image/jpeg'if data[:2]==b'\xff\xd8'else'image/png'
            content.extend([{'type':'text','text':item['label']},{'type':'image_url','image_url':{
                'url':f'data:{mime};base64,'+base64.b64encode(data).decode()}}])
        write(folder/'registration.json',{'provider':'campus','model':self.model,'api_format':'responses','native_tools':True,
            'request_sha256':record_digest(request),'image_sha256':hashes,'candidate_ids':list(candidate_ids),
            'automatic_retries':0,'worker_started':False,'robot_actions':0})
        self.client.transport_dir=folder/'transport'
        attempts=[]
        previous_observer=getattr(self.client,'attempt_observer',None)
        @contextmanager
        def observe(client):
            start=time.perf_counter();error=None
            try:
                with previous_observer(client) if previous_observer else nullcontext():
                    yield
            except BaseException as exc:
                error=exc
                raise
            finally:
                metadata=deepcopy(getattr(client,'last_response_metadata',{}))
                attempts.append({'wall_s':time.perf_counter()-start,
                    'status':'failed'if error is not None else'completed',
                    'error_type':type(error).__name__ if error is not None else None,
                    'transport_failure':metadata.get('transport_failure',False),
                    'usage':metadata.get('usage','unknown')})
        self.client.attempt_observer=observe
        began=time.perf_counter();attempted='unknown';usage='unknown'
        try:
            reply=self.client.complete([{'role':'user','content':content}],tools)
            attempted=True;usage=reply.get('usage','unknown')
            if attempts and attempts[-1]['status']=='completed':attempts[-1]['usage']=usage
            elapsed=time.perf_counter()-began;write(folder/'native-reply.json',reply)
            calls=reply['message'].get('tool_calls')or[]
            if len(calls)!=1 or calls[0]['function']['name']!='record_recovery':raise ValueError('Exactly one recovery tool reply required')
            text=calls[0]['function']['arguments']
            write(folder/'reply.json',{'text':text,'seconds':elapsed,'native_arguments_unchanged':True,'model':self.model,
                'usage':reply.get('usage','unknown')})
            decoded=self.decoder(text)if self.decoder else json.loads(text)
            if not isinstance(decoded,dict)or not isinstance(decoded.get('reason'),str)or not decoded['reason'].strip():
                raise ValueError('Recovery decoder returned no valid reason')
            if self.decoder is None:
                decision=decoded.get('decision');keys={'decision','reason','candidate_id'}if decision=='select'else{'decision','reason'}
                if decision not in ('select','defer')or set(decoded)!=keys:raise ValueError('Expected ID selection or defer')
                if decision=='select'and decoded['candidate_id']not in candidate_ids:raise ValueError('Unknown candidate selected')
            if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h for p,h in hashes.items()):raise ValueError('Review image changed')
            result={**decoded,'generation_attempted':True,'generation_s':elapsed,'model':self.model,'provider':'campus',
                'usage':reply.get('usage','unknown'),'request_sha256':record_digest(request)}
        except Exception as exc:
            result={'decision':'defer','reason':f'{type(exc).__name__}: {exc}','generation_attempted':attempted,'usage':usage,
                'generation_s':time.perf_counter()-began,'model':self.model,'provider':'campus'}
            # Keep a transport failure distinct from a completed model defer.
            write(folder/'failure.json',{'error':result['reason'],'response_metadata':getattr(self.client,'last_response_metadata',{}),
                'same_request_resubmitted':len(attempts)>1,'robot_actions':0})
        finally:
            self.client.attempt_observer=previous_observer
        from sketchik.timing import interval_union_seconds
        ended=time.perf_counter();recovery=getattr(self,'request_recovery',None)
        excluded=interval_union_seconds([*getattr(recovery,'pause_intervals',[]),
            *getattr(recovery,'failed_network_intervals',[])],began,ended)
        result.update(raw_call_wall_s=ended-began,network_excluded_wall_s=excluded,
            generation_s=max(0.,ended-began-excluded),
            successful_request_wall_s=sum(a['wall_s']for a in attempts if a['status']=='completed')if attempts else None,
            api_attempts=attempts,
            timing_scope='generation_s is effective call wall, not model-only inference. Successful request roundtrips remain counted.')
        write(folder/'choice.json',result)
        write(folder/'usage.json',{'model':self.model,'provider':'campus','attempts':len(attempts)if attempts else'unknown','balance_before':'unknown',
            'balance_after':'unknown','usage':result.get('usage','unknown'),'wall_s':result['generation_s'],
            'raw_call_wall_s':result['raw_call_wall_s'],'network_excluded_wall_s':excluded,'api_attempts':attempts})
        return result
