#!/usr/bin/env python3
"""Trusted no-weight HTTP fixture for real concurrent CLI smoke; never inference."""
import argparse,json,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True);args,_=p.parse_known_args()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,data,timing=False):
        raw=json.dumps(data).encode();self.send_response(200)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)))
        if timing:self.send_header('x-muse-inference-timings',json.dumps({'ttft_ms':1}))
        self.end_headers();self.wfile.write(raw)
    def do_GET(self):self.reply({'data':[{'id':'synthetic-no-weights'}]})
    def do_POST(self):
        json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        time.sleep(.02)
        self.reply({'model':'synthetic-no-weights','choices':[{'message':{'content':'0'},'finish_reason':'stop'}],'usage':{'completion_tokens':2,'prompt_tokens':1}},True)
ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
