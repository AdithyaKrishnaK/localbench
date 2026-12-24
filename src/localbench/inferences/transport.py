"""Trusted JSONL/HTTP seam. Text remains data; no grading or shell commands here."""
import json
import math
import select
import subprocess
import threading
import time
import urllib.request
from urllib.parse import urlparse

MAX_LINE = 4_000_000

def request(value):
    if not isinstance(value, dict) or set(value)-{'id','prompt','limit','seed','sampling'}:
        raise ValueError('invalid request fields')
    if not isinstance(value.get('id'),str) or not isinstance(value.get('prompt'),str) or not 0<len(value['prompt'])<=20000:
        raise ValueError('invalid request identity/prompt')
    if type(value.get('limit')) is not int or not 1<=value['limit']<=2048:
        raise ValueError('invalid token limit')
    if type(value.get('seed')) is not int or not 1<=value['seed']<=2**31-1:
        raise ValueError('invalid seed')
    if value.get('sampling','seeded') not in ('seeded','greedy'):
        raise ValueError('invalid sampling')
    return value

def response(value, req):
    if not isinstance(value,dict) or value.get('task')!=req['id']:
        raise ValueError('worker task mismatch')
    if value.get('answer') is not None and not isinstance(value['answer'],str):
        raise ValueError('worker answer must be text')
    for k in ('generated','elapsed'):
        v=value.get(k)
        if type(v) not in (int,float) or not math.isfinite(v) or v<0:
            raise ValueError('invalid '+k)
    if type(value['generated']) is not int or not 1<=value['generated']<=req['limit']:
        raise ValueError('invalid generated count')
    value.setdefault('ttft',None)
    ttft=value['ttft']
    if ttft is not None and (type(ttft) not in (int,float) or not math.isfinite(ttft) or ttft<0):
        raise ValueError('invalid ttft')
    if 'tokens' in value:
        if not isinstance(value['tokens'],list) or len(value['tokens'])!=value['generated'] or not all(type(t) is int for t in value['tokens']):
            raise ValueError('invalid tokens')
    if value.get('finish') not in ('stop','length'):
        raise ValueError('unsupported finish reason')
    return value

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('HTTP redirects forbidden')

class HTTPWorker:
    def __init__(self,url,timeout=650):
        parsed=urlparse(url)
        if parsed.scheme!='http' or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('inference URL must be explicit loopback HTTP')
        self.url=url.rstrip('/')+'/';self.timeout=timeout
        self.client=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        self.model=None
    def ready(self):
        with self.client.open(self.url+'models',timeout=2) as f:
            self.model=json.loads(f.read(MAX_LINE))['data'][0]['id']
    def ask(self,req):
        req=request(req)
        if self.model is None:self.ready()
        payload=dict(model=self.model,messages=[dict(role='user',content=req['prompt'])],max_tokens=req['limit'],temperature=0 if req.get('sampling')=='greedy' else .3,seed=req['seed'],top_p=1.0,reasoning_effort='low',stream=False)
        data,headers,elapsed=self._complete(payload,{'x-muse-inference-timings':'1'})
        timing=json.loads(headers.get('x-muse-inference-timings','{}'))
        choice=data['choices'][0]
        result=dict(task=req['id'],answer=choice['message'].get('content'),generated=data['usage']['completion_tokens'],prompt_tokens=data['usage']['prompt_tokens'],elapsed=elapsed,ttft=timing['ttft_ms']/1000 if 'ttft_ms' in timing else None,finish=choice.get('finish_reason'))
        return response(result,req)
    def _complete(self,payload,extra_headers=None):
        query=urllib.request.Request(self.url+'chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json',**(extra_headers or {})})
        start=time.monotonic()
        with self.client.open(query,timeout=self.timeout) as f:
            raw=f.read(MAX_LINE+1)
            if len(raw)>MAX_LINE:raise ValueError('HTTP response too large')
            data=json.loads(raw);headers=f.headers
        return data,headers,time.monotonic()-start
    def close(self):pass

class FermionHTTPWorker(HTTPWorker):
    """Fermion 0.3.26 Neutrino-2: total token budget includes hidden thinking.

    Vendor prefill_s is NOT TTFT. No true first-token timing is returned by the
    nonstreaming endpoint, so generic decode/TTFT metrics remain unmeasured.
    Raw provider stats are retained for separately labelled native throughput.
    """
    def __init__(self,url,timeout=650,effort='medium'):
        super().__init__(url,timeout)
        if effort not in ('none','low','medium','high','xhigh'):
            raise ValueError('invalid Fermion reasoning effort')
        self.effort=effort;self.model_info=None
    def ready(self):
        with self.client.open(self.url+'models',timeout=2) as f:
            data=json.loads(f.read(MAX_LINE))
        entries=data.get('data')
        if not isinstance(entries,list) or len(entries)!=1 or entries[0].get('id')!='neutrino-2':
            raise ValueError('Fermion server did not identify Neutrino-2')
        context=entries[0].get('context_window')
        if type(context) is not int or context<=0:raise ValueError('Fermion server omitted effective context window')
        self.model_info=entries[0];self.model='neutrino-2'
    def ask(self,req):
        req=request(req)
        if self.model is None:self.ready()
        # Mirror default_thinking_budget in the pinned vendor runtime explicitly:
        # never inherit the server's unrelated 16K max-new / 4K-thinking defaults.
        limit=req['limit']
        if self.effort=='none':thinking=0
        elif limit<768:thinking=limit//2
        elif self.effort=='low':thinking=min(2048,max(512,limit-1024))
        elif self.effort=='medium':thinking=min(4096,max(1024,limit-2048))
        elif self.effort=='xhigh':thinking=max(2048,limit-2048)
        else:thinking=min(12288,max(2048,limit-2048))
        thinking=min(limit,thinking)
        payload=dict(model=self.model,messages=[dict(role='user',content=req['prompt'])],max_tokens=limit,temperature=0 if req.get('sampling')=='greedy' else .3,seed=req['seed'],top_p=1.0,reasoning_effort=self.effort,thinking_budget=thinking,stream=False)
        data,headers,elapsed=self._complete(payload)
        if not isinstance(data,dict) or 'error' in data or data.get('model')!='neutrino-2':
            raise ValueError('Malformed Fermion response or wrong model identity')
        choices=data.get('choices')
        if not isinstance(choices,list) or len(choices)!=1:raise ValueError('Malformed Fermion choices')
        choice=choices[0];message=choice.get('message')
        if not isinstance(message,dict) or not isinstance(message.get('content'),str) or message.get('tool_calls'):
            raise ValueError('Fermion final content must be explicit text, not missing content or a tool call')
        usage=data['usage'];stats=data.get('fermion_stats')
        if not isinstance(stats,dict):raise ValueError('invalid fermion_stats')
        if 'completion_tokens' not in stats or stats['completion_tokens']!=usage['completion_tokens']:
            raise ValueError('Fermion completion count mismatch')
        vendor_finish=choice.get('finish_reason')
        repetition=stats.get('stopped_repetition',False)
        if type(repetition) is not bool:raise ValueError('invalid Fermion repetition flag')
        if vendor_finish=='length' and usage['completion_tokens']<limit and not repetition:
            raise ValueError('Fermion effective token budget below requested limit (possible context clamp)')
        # Vendor RepeatGuard returns stop despite cutting generation short. Such
        # partial answers must never become scored completions.
        finish='length' if repetition else vendor_finish
        prefill=stats.get('prefill_s')
        if prefill is not None and (type(prefill) not in (int,float) or not math.isfinite(prefill) or prefill<0):
            raise ValueError('invalid Fermion prefill time')
        native_rate=stats.get('decode_tok_s')
        if native_rate is not None and (type(native_rate) not in (int,float) or not math.isfinite(native_rate) or native_rate<0):
            raise ValueError('invalid Fermion native decode rate')
        native_seconds=usage['completion_tokens']/native_rate if native_rate else None
        result=dict(task=req['id'],answer=choice['message'].get('content'),generated=usage['completion_tokens'],prompt_tokens=usage['prompt_tokens'],elapsed=elapsed,ttft=None,finish=finish,provider_finish_reason=vendor_finish,provider_model_info=self.model_info,fermion_stats=stats,usage=usage,prefill_seconds=prefill,provider_decode_seconds=native_seconds,request_settings=dict(max_tokens=limit,thinking_budget=thinking,reasoning_effort=self.effort,temperature=payload['temperature'],top_p=1.0,seed=req['seed']),timing_note='prefill_s is provider prefill duration, not observed TTFT; native decode_tok_s includes provider-specific counting')
        return response(result,req)

class JSONLWorker:
    def __init__(self,command,stderr,timeout=650):
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,start_new_session=True)
        from ..runtime import track_process
        track_process(self.process)
        self.timeout=timeout;self.lock=threading.Lock()
    def ask(self,req):
        req=request(req)
        with self.lock:
            self.process.stdin.write((json.dumps(req)+'\n').encode());self.process.stdin.flush()
            # Unbuffered one-byte reads avoid select() against a buffered reader.
            stop=time.monotonic()+self.timeout;line=bytearray()
            import os
            while not line.endswith(b'\n'):
                left=stop-time.monotonic()
                if left<=0 or not select.select([self.process.stdout],[],[],left)[0]:raise TimeoutError('worker stalled')
                byte=os.read(self.process.stdout.fileno(),1)
                if not byte:raise RuntimeError('worker exited')
                line.extend(byte)
                if len(line)>MAX_LINE:raise ValueError('worker response too large')
            return response(json.loads(line),req)
    def close(self):
        from ..runtime import stop_process
        stop_process(self.process)
        self.process.stdin.close();self.process.stdout.close()
