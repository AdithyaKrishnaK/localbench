"""Build inside SRT, never import from inference workers."""
import itertools as it, json, math, random, hashlib
from pathlib import Path
import argparse,os
if os.environ.get('SANDBOX_RUNTIME')!='1':raise RuntimeError('Generate only inside SRT')
parser=argparse.ArgumentParser();parser.add_argument('--aime',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
rng=random.Random(459310)
rows=[]
def add(cat,name,prompt,answer,cal=False,**extra):
    rows.append(dict(id=name,category=cat,split='cal' if cal else 'score',prompt=prompt,answer=answer,**extra))

aime=json.loads(Path(args.aime).read_text())['rows']
for ix in (7,12,14,1,17,18):
    r=aime[ix]['row'];add('math','aime-'+str(r['id']),r['problem']+'\nReturn only the integer (0–999).',int(r['answer']),ix==7,source=r['url'])

science=[
('orbit','A satellite initially in a circular orbit of radius R gets a tangential prograde impulse increasing speed by 20%. Neglect drag. Find its new apoapsis radius divided by R.',1.44/.56),
('thermal','An insulated rigid tank contains 2 mol of ideal monatomic gas at 300 K. A partition separates 3 mol of ideal diatomic gas at 620 K. Remove partition. No vibration, reaction or work. Equilibrium temperature in kelvin?',(2*3*300+3*5*620)/21),
('coupled','Three equal masses m slide on a line. Four identical springs k connect wall–mass–mass–mass–wall. A fifth spring of stiffness 2k connects the middle mass to ground. Give the smallest squared angular frequency in units k/m.',3-math.sqrt(3)),
('probability','A source emits an independent pulse each second with probability 0.18. A detector triggers independently on 85% of pulses or on 4% of empty seconds. Given exactly 3 triggers in 5 seconds, what is the probability exactly 3 pulses were emitted?',sum(math.comb(3,k)*(.18*.85)**k*(.82*.04)**(3-k)*math.comb(2,3-k)*(.18*.15)**(3-k)*(.82*.96)**(k-1) for k in range(1,4))/(.18*.85+.82*.04)**3/(.18*.15+.82*.96)**2),
('circuit','Initially uncharged 4 uF capacitor to ground at node X. From t=0 connect X through 3 kohm to +12 V and through 6 kohm to ground. At 8 ms disconnect the 12 V branch only. Voltage at X at 20 ms in volts?',8*(1-math.exp(-1))*math.exp(-.5)),
('relativity','Two probes A and B move at +0.8c and -0.6c in the lab and cross at the origin. At lab t=10 s A emits light towards B. What does B’s clock (zero at crossing) read at reception, in seconds?',(10+8)/.4*.8),
('diffusion','A spherical absorbing sink of radius 2 sits inside a concentric spherical shell of radius 10 held at solute concentration 3. Diffusivity 4, steady radial diffusion without sources, sink surface concentration 0. In consistent units give total inward flux integrated over the sink, divided by pi.',4*4*3/(1/2-1/10))]
for i,(key,p,a) in enumerate(science):add('science',key,p+' Return only a decimal number within 0.001 absolute error.',a,i<2)

# Oracles favor simple exhaustive solutions. Candidates see only the specification.
def shortest(x):
    a,k=x;return min((j-i for i in range(len(a)) for j in range(i+1,len(a)+1) if sum(a[i:j])>=k),default=-1)
def schedule(x):
    z=[0]*(1+max((b for a,b,w in x),default=0))
    for t in range(1,len(z)):z[t]=max([z[t-1]]+[z[a]+w for a,b,w in x if b==t])
    return z[-1]
def flips(x):
    s,k=x;a=list(map(int,s));count=0
    for i in range(len(a)-k+1):
        if a[i]==0:
            count+=1
            for j in range(i,i+k):a[j]^=1
    return count if all(a) else -1
def swaps(x):
    a,b=x;return sum(a[i]>a[j]+b for i in range(len(a)) for j in range(i+1,len(a)))
def paths(x):
    n=len(x);dp=[0]*n;dp[0]=1
    for r in x:
        for j,v in enumerate(r):dp[j]=0 if v else dp[j]+(dp[j-1] if j else 0)
    return dp[-1]
def rotation(x):return min((x[i:]+x[:i] for i in range(len(x))),default='')
def cover(x):
    s,t=x
    return min((s[i:j] for i in range(len(s)) for j in range(i+1,len(s)+1) if all(s[i:j].count(c)>=t.count(c) for c in set(t))),key=len,default='')
def ttl(x):
    cap,ops=x;cache={};out=[]
    for time,key in ops:
        cache={k:v for k,v in cache.items() if v>time};out.append(int(key in cache));cache.pop(key,None);cache[key]=time+4
        if len(cache)>cap:del cache[next(iter(cache))]
    return out
def merge(x):
    z=[]
    for a,b in sorted(x):
        if z and a<z[-1][1]:z[-1][1]=max(z[-1][1],b)
        else:z.append([a,b])
    return z
def groups(x):
    n,edges=x;labels=list(range(n))
    for a,b in edges:
        u,v=labels[a],labels[b];labels=[u if k==v else k for k in labels]
    return len(set(labels))
def prefix(x):
    a,k=x;return sum(sum(a[i:j])==k for i in range(len(a)) for j in range(i+1,len(a)+1))
def unique(x):return [a for i,a in enumerate(x) if a not in x[:i]]
def gaps(x):return max([0]+[b-a for a,b in zip(sorted(x),sorted(x)[1:])])
R=rng.randrange
def arr(n):return [R(-8,9) for _ in range(n)]
def word(n):return ''.join(rng.choice('abca') for _ in range(n))
def intervals(n):return [[a,a+R(1,7)] for a in (R(10) for _ in range(n))]
code=[(shortest,'[integer array, k]. Length of shortest nonempty contiguous subarray with sum >= k, else -1. Negatives allowed.',lambda n:[arr(n),R(-4,14)]),
(schedule,'List of [start,end,value] jobs. Max total value of a nonoverlapping subset, half-open intervals, empty subset allowed.',lambda n:[ab+[R(-4,14)] for ab in intervals(n)]),
(flips,'[binary string, k]. Minimum flips of exactly k consecutive bits to make all bits 1, or -1. k>=1.',lambda n:[''.join(rng.choice('01') for _ in range(n)),R(1,6)]),
(paths,'Square 0/1 grid. Count top-left to bottom-right paths moving right/down avoiding cells equal to 1, including endpoints.',lambda n:[[int(R(6)==0) for _ in range(n+1)] for _ in range(n+1)]),
(cover,'[s,t] lowercase strings, t nonempty. Shortest substring of s containing all characters of t with multiplicity, leftmost tie, empty string if impossible.',lambda n:[word(n),word(R(1,5))]),
(rotation,'String. Lexicographically smallest cyclic rotation, empty for empty.',word),
(swaps,'[integer array,b]. Count pairs i<j with a[i]>a[j]+b.',lambda n:[arr(n),R(-6,6)])]
bugs=[(ttl,'[capacity, list of [time,key]] with nondecreasing integer times. Each request reports hit as 1 or miss as 0, then inserts or refreshes that key for exactly 4 time units. Expire before lookup at expiry time. Evict least recently requested live key if over capacity. Capacity may be 0. Return list of hit flags.',lambda n:[R(4),[[t,R(4)] for t in sorted(R(15) for _ in range(n))]],'''    cap, ops=x
    cache={}; out=[]
    for t,k in ops:
        out.append(int(k in cache and cache[k]>=t))
        cache[k]=t+4
        if len(cache)>cap: del cache[next(iter(cache))]
    return out'''),
(merge,'Unsorted [start,end] half-open intervals. Return sorted merged intervals as lists. Only positive-length overlaps merge, not adjacency.',intervals,'''    z=[]
    for a,b in x:
        if z and a<=z[-1][1]: z[-1][1]=b
        else: z.append([a,b])
    return z'''),
(groups,'[n,edges], undirected edges on vertices 0..n-1. Return connected component count including isolates. Duplicates and self-loops allowed.',lambda n:[n+1,[[R(n+1),R(n+1)] for _ in range(n)]],'''    n,edges=x
    labels=list(range(n))
    for a,b in edges: labels[b]=labels[a]
    return len(set(labels))'''),
(prefix,'[integer array,k]. Return number of nonempty contiguous subarrays with sum k. Negatives allowed.',lambda n:[arr(n),R(-4,5)],'''    a,k=x
    seen={}; total=ans=0
    for v in a:
        total+=v
        seen[total]=1
        ans+=seen.get(total-k,0)
    return ans'''),
(unique,'List of integers. Return distinct values preserving first occurrence order.',arr,'    return sorted(set(x))'),
(gaps,'List of integers. Largest adjacent difference after sorting, 0 if fewer than two elements.',arr,'    return max(b-a for a,b in zip(x,x[1:]))')]
for items,cat in [(code,'coding'),(bugs,'debug')]:
 for i,(f,p,make,*bad) in enumerate(items):
    tests=[]
    for n in list(range(19))*3:
        x=make(n);tests.append([x,f(x)])
    header='Write' if not bad else 'Repair and return the replacement for'
    spec=header+' a single Python function solve(x). x is: '+p+' Input sizes <=20 for sequences except job times. No imports, I/O, recursion, annotations, decorators, other functions or private attributes. Builtins: range len enumerate zip sorted reversed list tuple set dict sum min max abs all any int str bool float divmod round next iter. Return Python source only.'
    if bad:spec+='\nBuggy source:\ndef solve(x):\n'+bad[0]
    add(cat,f.__name__,spec,tests,i>=5)
# Generate satisfiable orderings, require unique solutions by exhaustive enumeration.
for z in range(5):
 n=7 if z==0 else 8;names='ABCDEFGH'[:n];goal=rng.sample(list(names),n);possible=list(it.permutations(names));clues=[]
 while len(possible)>1:
    a,b,c=rng.sample(list(names),3);kind=R(4)
    def prop(s):
        i,j,k=map(s.index,(a,b,c));return [i<j,abs(i-j)==2,(i-j)*(i-k)<0,abs(i-j)<abs(i-k)][kind]
    yes=prop(goal);remain=[s for s in possible if prop(s)==yes]
    if len(remain)==len(possible):continue
    text=[f'{a} precedes {b}',f'{a} is exactly two positions from {b}',f'{a} lies strictly between {b} and {c}',f'{a} is closer to {b} than to {c}'][kind]
    clues.append(('TRUE: ' if yes else 'FALSE: ')+text);possible=remain
 assert list(possible[0])==goal
 add('logic','order'+str(z),'Arrange '+names+' in a line. Distances are absolute position differences. Return only the ordered letters without spaces.\n'+'\n'.join(clues),''.join(goal),z==0)

for z in range(5):
 data=[[i,rng.choice(['east','west','north']),R(2,21),R(1,10)] for i in range(12)]
 rules=['keep only east or west, sort descending by a*b then ascending id','exclude north and odd a, sort by ascending a+b then descending id','keep rows with a>b, sort by ascending region name then descending a then ascending id','exclude east and every row where a+b is odd, sort by descending b then descending id','keep rows with even id or region north, sort by ascending absolute difference of a and b then ascending id']
 def filt(r):
    i,d,a,b=r;return [d!='north',d!='north' and a%2==0,a>b,d!='east' and (a+b)%2==0,i%2==0 or d=='north'][z]
 def key(r):
    i,d,a,b=r;return [(-a*b,i),(a+b,-i),(d,-a,i),(-b,-i),(abs(a-b),i)][z]
 selected=sorted(filter(filt,data),key=key)[:4];assert selected
 out=[f'{d[0].upper()}{i:02d}:{a*b:03d}' for i,d,a,b in selected];checksum=sum((j+1)*r[2]*r[3] for j,r in enumerate(selected))%97
 add('format','transform'+str(z),'Rows [id,region,a,b]: '+json.dumps(data)+'. '+rules[z]+'. After sorting keep up to four. Return exactly one line: uppercase region initial followed by two-digit zero-padded id, colon, three-digit zero-padded product a*b per row. Join with |. Append # and a two-digit zero-padded checksum: sum of product times 1-based output position, modulo 97. No spaces.', '|'.join(out)+f'#{checksum:02d}',z==0)

for z in range(6):
 count=[82,180,90,132,182,226][z];records=[];target=R(count);ts=R(31,70);dest=rng.sample(range(count),count);values=rng.sample(range(100,990),count)
 for i in range(count):
    records.extend([f'S{i} A{dest[i]}',f'A{i} V{values[i]}'])
 for ix in rng.sample(range(count),14)+[target]:
    for when in rng.sample(range(1,99),3):records.append(f'S{ix} A{R(count)} @{when}')
 rng.shuffle(records);candidates=[a for a in records if a.startswith(f'S{target} ')];valid=[a for a in candidates if '@' not in a or int(a.split('@')[1])<=ts];chosen=max(valid,key=lambda a:int(a.split('@')[1]) if '@' in a else 0);account=int(chosen.split()[1][1:]);answer=[account,values[account]]
 add('retrieval','ledger'+str(z),'S numbers point to A accounts. For each S the unmarked mapping is initial; updates @time replace it in chronological order. A records give immutable V values.\n'+'\n'.join(records)+f'\nAt time {ts} inclusive, for S{target} return only a JSON array of two integers [account number, value] without letter prefixes.',answer,z<2)

for z in range(5):
 # Discrete capacity planning with failure domains and heterogeneous costs.
 while True:
    hosts=[[rng.choice('ABC'),R(4,16),R(5,22),R(1,8)] for _ in range(10)];need=R(16,30);budget=R(18,31);options=[]
    for mask in range(1024):
        ids=[i for i in range(10) if mask>>i&1];h=[hosts[i] for i in ids]
        if sum(v[3] for v in h)>budget:continue
        if min(sum(v[1] for v in h if v[0]!=zone) for zone in 'ABC')<need:continue
        options.append((sum(v[2] for v in h),len(ids),ids))
    if len(options)>3 and len(min(options)[2])>=4:break
 add('architecture','capacity'+str(z),f'Choose servers by zero-based index. Rows [zone,throughput,cost,power]: {hosts}. Total power <= {budget}. After losing ANY one zone (A,B,C), remaining throughput must be >= {need}. Minimize total original cost, then number of servers, then lexicographic order of sorted indices. Return only JSON array of selected indices ascending.',min(options)[2],z==0)

for z in range(5):
 names=rng.sample('api jobs cache store proxy index audit queue router'.split(),6);start=names[0];state={}
 for j,name in enumerate(names):
    edges=[[[1,2],[3],[4],[5],[],[]],[[1,3],[2],[4],[2,5],[],[]],[[1],[2,3],[4],[4,5],[],[]],[[1,2,3],[4],[5],[4,5],[],[]],[[1,4],[2,5],[3],[4],[],[]]][z]
    state[name]=dict(version=R(10,90),dependencies=[names[k] for k in edges[j]],owner=rng.choice(['ops','infra','release']),healthy=j>=4)
 add('agent','incident'+str(z),f'Restore {start} and its unhealthy dependencies. First inspect the root. Each turn return ONE JSON object and no other text. Use {{"op":"inspect","service":"name"}} to read a service. Inspect dependencies before changing them. All dependencies must be healthy before fixing a service. To fix use {{"op":"fix","service":"name","version":current_integer,"owner":"current_owner"}}. Never modify a healthy service. When restored return {{"op":"done"}}. Maximum 13 turns. Errors consume turns.',state,z==0,start=start)

assert len(rows)==52 and len({r['id'] for r in rows})==52 and sum(r['split']=='score' for r in rows)==40
payload=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows).encode();file=Path(args.output)
assert hashlib.sha256(payload).hexdigest()=='e16b1a02e2908f3ec5fe6137b1c2c09ce2a8dd6b20099d33a6b268158506d27a','Generator output differs from frozen suite'
if file.exists():assert file.read_bytes()==payload,'Frozen benchmark differs; create a new version'
else:file.write_bytes(payload)
print(hashlib.sha256(payload).hexdigest(),len(rows))
