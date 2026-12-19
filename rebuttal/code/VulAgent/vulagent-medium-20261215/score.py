"""Score sealed pairs only after the inference cache has closed, with a request-by-request audit."""
from collections import Counter
import numpy as np
import run
from run import Path,json,compact,digest,load,params,rows

def usage(state):
    total=Counter()
    for call in state['calls'].values():
        u=next((a['usage'] for a in reversed(call['attempts']) if a.get('usage')),None)
        if u: total.update({k:u[k] for k in ('prompt_tokens','completion_tokens')})
    return total

def audit(r,x):
    assert x['key']==r['key'] and x['status']!='active'
    seq=[]
    def access(stage,prior=None):
        seq.append(stage)
        msgs,spec=run.build(r,stage,prior)
        call=x['calls'][stage]
        assert digest(compact([msgs,spec,params]).encode())==call['request_sha256']
        attempts=call['attempts']
        assert 1<=len(attempts)<=3 and all(a['status']=='timeout' for a in attempts[:-1])
        a=attempts[-1]
        if a['status']!='success': raise run.Failure(a['status'])
        assert a['finish']=='stop' and min(a['usage'][k] for k in ('prompt_tokens','completion_tokens'))>0
        assert run.validate(spec,a['raw'])==a['parsed']
        return a['parsed']
    try: result=run.process(r,access)
    except run.Failure as e:
        assert str(e)==x['status'] and 'prediction' not in x
    else: assert x['status']=='success' and x['prediction'] is result
    assert seq==list(x['calls'])

def measure(pairs,states):
    valid=[]
    for p in sorted(pairs,key=lambda r:r['idx']):
        v,f=states[p['positive']],states[p['negative']]
        if v['status']==f['status']=='success':
            valid.append((int(v['prediction']),int(f['prediction']),usage(v)+usage(f),len(v['calls'])+len(f['calls'])))
    n=len(valid)
    if not n:return dict(total=len(pairs),n=n)
    counts=Counter((v,f) for v,f,u,k in valid)
    c,r=counts[1,0],counts[0,1]
    delta=np.array([v-f for v,f,u,k in valid])
    bootstrap=delta[np.random.default_rng(42).integers(n,size=(10000,n))].mean(axis=1)
    assert delta.sum()==c-r
    return dict(total=len(pairs),n=n,correct=c,reverse=r,both_vulnerable=counts[1,1],both_benign=counts[0,0],
        A=(c+r)/n,B=c/(c+r) if c+r else None,NPDS=(c-r)/n,bootstrap95=np.quantile(bootstrap,[.025,.975]).tolist(),
        accuracy=(n+c-r)/(2*n),FPR=(r+counts[1,1])/n,TPR=(c+counts[1,1])/n,
        calls_per_function=sum(k for v,f,u,k in valid)/(2*n),
        **{key:sum(u[key] for v,f,u,k in valid)/(2*n) for key in ['prompt_tokens','completion_tokens']})

def main():
    key=load('answer_key.json','9e19230d3fe2044686a9de3234abb0bebe8d8415fd35e25f7352fb7ef50557a7')
    states={r['key']:json.loads(Path('out',r['key']+'.json').read_bytes()) for r in rows}
    assert len(states)==870 and {k for p in key for k in [p['positive'],p['negative']]}==set(states)
    for r in rows: audit(r,states[r['key']])
    attempts=[a for s in states.values() for call in s['calls'].values() for a in call['attempts']]
    attempts.extend(a for s in states.values() for a in s.get('prior_timeouts',[]))
    results=dict(settings=params,functions=Counter(s['status'] for s in states.values()),
        attempts=Counter(a['status'] for a in attempts),reasoning_seen=sum(a['reasoning_seen'] for a in attempts),
        recorded_tokens={k:sum(a.get('usage',{}).get(k,0) for a in attempts) for k in ('prompt_tokens','completion_tokens')},
        official=measure(key,states),same_commit=measure([p for p in key if p['same_commit']],states))
    Path('results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps(results,indent=2))
if __name__=='__main__': main()
