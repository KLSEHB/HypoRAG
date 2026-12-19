"""Create a blinded, fixed PrimeVul-v0.1 paired test benchmark for a constrained VulAgent evaluation."""
import json, re, hashlib, random, collections
from pathlib import Path
def sha(b): return hashlib.sha256(b).hexdigest()
def norm(s): return re.sub(r"\s+","",s).replace('\\"','"').replace("\\'","'")
def dump(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def read(p,d):
    b=Path(p).read_bytes()
    assert sha(b)==d
    return b.decode('utf8')
raw=read('test.jsonl','384758c25142b640f1768bb0d334c43f315c580022ae94973c66e77128fb3821')
data=list(map(json.loads,raw.splitlines()))
ctx=json.loads(read('source/primevul_zh_format_complete.json','7e1b7cbe42a009f4ab3146564b5b2496b4a528cb26bf4d480233be3a7786563b'))
assert len(data)==870
mapping={}
for i,r in enumerate(ctx):
    for field in ('vulnerableMethods_before','vulnerableMethods_after'):
        for method in r[field]:
            c=norm(method['raw_code'])
            if c:
                assert mapping.setdefault(c,i)==i
stats=collections.Counter()
blind=[]; key=[]
for a,b in zip(data[::2],data[1::2]):
    assert (a['target'],b['target'])==(1,0)
    if a['commit_id']!=b['commit_id']: stats['different_commit']+=1
    x,y=[norm(e['func']) for e in (a,b)]
    i,j=mapping.get(x),mapping.get(y)
    assert i==j,(i,j)
    c=ctx[i]['code_context'] if i is not None else ''
    if not c: stats['missing' if i is None else 'empty']+=1
    elif any(code in norm(c) for code in (x,y)):
        stats['masked_full_method']+=1; c=''
    else:
        c=re.sub(r'https?://\S+/commit/[a-f0-9]+','[link]',c)
        assert not re.search(r'(?i)\b(CVE-\d|CWE-\d|ground.truth|vulnerableMethods_|commit_hash)',c)
        stats['context']+=1
    keys=[]
    for n,e in enumerate((a,b)):
        k=sha(('blind-42-'+str(len(blind))).encode())[:24]
        clean='\n'.join(re.sub(r'^\s*\d+:(?=\s)','',line) for line in e['func'].splitlines()).rstrip('\n')
        numbered='\n'.join(f'{z:>4d}: {line}' for z,line in enumerate(clean.splitlines(),1))
        blind.append(dict(key=k,code=numbered,context=c));keys.append(k)
    key.append(dict(idx=a['idx'],fixed_idx=b['idx'],positive=keys[0],negative=keys[1],same_commit=a['commit_id']==b['commit_id']))
assert len(set(r['key'] for r in blind))==870 and len(set(r['idx'] for r in key))==435
random.Random(42).shuffle(blind)
dump('answer_key.json',key)
dump('blind.json',blind)
roles={}
for path in sorted(Path('source').glob('*Agent.txt')):
    t=path.read_text(encoding='utf8')
    name=path.stem
    lines=t.splitlines()
    if name=='MetaAgent': roles[name]=t.split('INPUTS')[0]
    elif name=='AggregatorAgent': roles[name]='\n'.join(lines[:7]+lines[16:27])
    elif name=='UnifiedPrunerAgent': roles[name]='\n'.join(lines[22:41])
    elif name=='FinalValidatorAgent': roles[name]='\n'.join(lines[14:19]+lines[27:68])
    elif name=='TriggerPlannerAgent': continue
    else: roles[name]=re.split(r'OUTPUT \(STRICT JSON\)|#### 4  Output Format',t)[0].strip()
    assert not re.search(r'\{(?:code|function_code|name|proj|url|all_agent_outputs)\}',roles[name])
assert len(roles)==14
dump('roles.json',roles)
manifest=dict(upstream='HotFrom/VulAgent',commit='6d2b96dbaf75b894e12792701309dd5b34c85ce2',stats=stats,
    digests={p:sha(Path(p).read_bytes()) for p in ['roles.json','blind.json','test.jsonl','answer_key.json']})
dump('manifest.json',manifest)
print(manifest)
