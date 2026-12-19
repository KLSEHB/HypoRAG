"""Separate logical evaluation usage from the service attempts actually reported by workers."""
import re,tarfile,json,collections
from pathlib import Path
from finish import archive
def main():
    events=[]; done=collections.Counter()
    for p in sorted(Path('logs_saved').glob('*.log')):
        for line in p.read_text(encoding='utf8').splitlines():
            fields=line.split()
            if fields and fields[0]=='done' and not p.name.startswith('va-retry'):done[fields[1]]+=1
            if len(fields)==5 and re.fullmatch('[a-f0-9]{24}',fields[0]):
                k,s,status,n,thought=fields
                events.append((k,s,status,int(n) if n!='None' else 0,p.name))
    states=[json.loads(p.read_bytes()) for p in Path('out').glob('*.json')]
    totals=json.loads(Path('results.json').read_bytes())
    assert len(states)==len(done)==870
    present=collections.Counter((r['key'],s,a['status'],a.get('usage',{}).get('completion_tokens',0)) for r in states for s,c in r['calls'].items() for a in c['attempts'])
    logged=collections.Counter(e[:4] for e in events)
    assert not (present-logged)
    issued=sum(e[3] for e in events)
    retained=totals['recorded_tokens']['completion_tokens']
    assert retained==sum(k[3]*v for k,v in present.items())
    workers=collections.defaultdict(set)
    for k,s,status,n,w in events:
        if not w.startswith('va-retry'): workers[k].add(w)
    extra=collections.Counter(e[2] for e in events)
    extra.subtract(totals['attempts'])
    assert min(extra.values())>=0
    summary=dict(primary_functions=len(done),primary_multiworker=sum(len(v)>1 for v in workers.values()),
        primary_repeated_finish=sum(n>1 for n in done.values()),logged_attempts=len(events),
        logged_attempt_status=collections.Counter(e[2] for e in events),extra_attempts_by_status=extra,
        logged_completion_tokens=issued,retained_completion_tokens=retained,
        extra_completion_tokens=issued-retained,
        note='Only calls with recorded usage. No input token count for overwritten responses. Timeouts without usage excluded from token counts.')
    print(json.dumps(summary,indent=2))
    Path('accounting.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
if __name__=='__main__':main()
