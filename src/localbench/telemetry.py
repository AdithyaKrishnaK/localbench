"""Best-effort numeric-only RSS telemetry. Never inspect raw inference outputs.
RSS is resident memory, not physical footprint or GPU allocation attribution.
"""
import json
import platform
import subprocess
import threading
import time


def sample(pid):
    system=platform.system()
    result={'time':time.time(),'platform':system,'rss_available':False,'mac_telemetry_available':system=='Darwin','optional_counters_available':False}
    if pid is None:return result
    try:
        text=subprocess.check_output(['ps','-axo','pid=,ppid=,rss='],text=True)
        rows=[tuple(map(int,line.split())) for line in text.splitlines() if line.strip()]
        wanted={pid}
        while True:
            children={p for p,parent,rss in rows if parent in wanted}
            if children<=wanted:break
            wanted|=children
        if any(p==pid for p,parent,rss in rows):
            result.update(rss_available=True,tree_rss_bytes=sum(rss*1024 for p,parent,rss in rows if p in wanted))
    except (OSError,ValueError,subprocess.CalledProcessError):pass
    if system=='Darwin':
        try:
            import re
            swap=subprocess.check_output(['sysctl','-n','vm.swapusage'],text=True)
            match=re.search(r'used\s*=\s*([\d.]+)M',swap)
            if match:result['system_swap_bytes']=int(float(match[1])*1024**2)
        except (OSError,subprocess.CalledProcessError):pass
    return result

class Monitor:
    def __init__(self,pid,path):self.pid=pid;self.path=path;self.stop=threading.Event()
    def __enter__(self):
        def work():
            with open(self.path,'x') as f:
                while True:
                    print(json.dumps(sample(self.pid)),file=f,flush=True)
                    if self.stop.wait(.5):break
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join()
