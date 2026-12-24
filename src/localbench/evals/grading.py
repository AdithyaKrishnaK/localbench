import copy,hashlib,json,subprocess,sys,time,re,math,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def require_sandbox():
    if not __debug__ or os.environ.get('LOCALBENCH_SANDBOX') != '1' or os.environ.get('SANDBOX_RUNTIME') != '1':
        raise RuntimeError('Grading must run via localbench SRT launcher; no host fallback')

def code_test(text,tests):
    require_sandbox()
    if text.startswith('```') and text.endswith('```'):text='\n'.join(text.splitlines()[1:-1])
    with subprocess.Popen([sys.executable,'-I','-S',str(ROOT/'judge.py')],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env={'LOCALBENCH_SANDBOX':'1','SANDBOX_RUNTIME':'1'},cwd=ROOT) as p:
        try:
            p.stdin.write(json.dumps([text,tests]).encode());p.stdin.close()
            stop=time.monotonic()+5
            while p.poll() is None:
                if time.monotonic()>stop:return 'timeout'
                time.sleep(.02)
            return {0:'correct',1:'wrong',2:'invalid',3:'resource',-9:'resource',-14:'timeout',-24:'timeout'}.get(p.returncode,'invalid')
        finally:
            if p.poll() is None:p.kill()

def grade(row,text):
    require_sandbox()
    if row.get('level') == 'level01':
        return 'correct' if grade_level01(row,text.strip()) else ('invalid' if not text.strip() else 'wrong')
    a=row['answer'];text=text.strip();cat=row['category']
    if not text:return 'invalid'
    try:
        if cat in ('coding','debug'):return code_test(text,a)
        if cat=='math':
            if not re.fullmatch('[0-9]{1,3}',text):return 'invalid'
            ok=int(text)==a
        elif cat=='science':
            v=float(text);ok=math.isfinite(v) and abs(v-a)<=.001
        elif cat in ('architecture','retrieval'):
            v=json.loads(text)
            if not isinstance(v,list) or not all(type(i)==int for i in v):return 'invalid'
            ok=v==a
        elif cat in ('logic','format'):ok=text==a
        else:raise RuntimeError(cat)
    except (ValueError,TypeError,RecursionError):return 'invalid'
    return 'correct' if ok else 'wrong'

class Incident:
    def __init__(self,r):
        require_sandbox()
        self.state=copy.deepcopy(r['answer']);self.root=r['start'];self.seen=set();self.known={self.root};self.errors=0
    def step(self,text):
        try:
            v=json.loads(text);op=v['op']
            if op=='done' and len(v)==1:return ('correct' if self.state[self.root]['healthy'] else 'wrong'),''
            k=v['service'];assert k in self.known;s=self.state[k]
            if op=='inspect' and len(v)==2:
                self.seen.add(k);self.known.update(s['dependencies']);return None,json.dumps(s,separators=(',',':'))
            assert op=='fix' and k in self.seen and not s['healthy'] and len(v)==4
            assert type(v['version'])==int and v['version']==s['version'] and s['owner']==v['owner']
            assert all(d in self.seen and self.state[d]['healthy'] for d in s['dependencies'])
            s['healthy']=True;s['version']+=1;return None,'restored'
        except (KeyError,AssertionError,ValueError,TypeError,RecursionError):
            self.errors+=1;return None,'rejected: check schema, inspection, health, owner, version or dependencies'

COLORS=set('AMBER AQUA AZURE BEIGE BLACK BLUE BROWN CORAL CRIMSON CYAN GOLD GRAY GREEN GREY INDIGO LIME MAGENTA MAROON NAVY OLIVE ORANGE PINK PURPLE RED SILVER TEAL VIOLET WHITE YELLOW'.split())
def grade_level01(row,text):
    require_sandbox()
    """Original full_eval.py behavior; code tasks compare literals, never exec."""
    import ast
    group,key=row['id'].split('-',1);a=row['answer']
    if group=='knowledge':return text.upper()==a
    if group=='logic':return text.lower() in (a,a.strip('()'))
    if group in ('math','retrieval'):return text==a
    try:
        if group=='code':return ast.literal_eval(text)==ast.literal_eval(a)
        if group=='tool':return json.loads(text)==[{'name':'lookup','arguments':{'city':'Paris','day':'tomorrow'}},{'name':'order','arguments':{'product':'apples','quantity':7}}][int(key)]
        if group=='format':
            if key=='0':
                parts=text.split(';');return len(set(parts))==len(parts)==3 and parts==sorted(parts) and set(parts)<=COLORS
            if key=='1':return json.loads(text)==[65,52,39,26,13]
            return bool(re.fullmatch(r'(?:[a-zA-Z]+\s+){5}sunshine',text))
    except (SyntaxError,ValueError,TypeError,RecursionError):return False
    raise ValueError(row['id'])
