"""Rebuild the scored report and archive checksum manifest from the two immutable archives."""
import run,score,tarfile,json,shutil
from collections import Counter
from pathlib import Path
def archive(name,prefix):
    result={}
    with tarfile.open(name) as tar:
        for m in tar.getmembers():
            if m.name.startswith(prefix) and m.name.endswith('.json'):
                x=json.load(tar.extractfile(m))
                assert m.name==prefix+x['key']+'.json' and x['key'] not in result
                result[x['key']]=x
    return result
def main():
    initial=archive('primary.tar','out/')
    retry=archive('supplement.tar','low/out/')
    key=run.load('answer_key.json','9e19230d3fe2044686a9de3234abb0bebe8d8415fd35e25f7352fb7ef50557a7')
    assert len(initial)==870 and set(retry)=={k for k,v in initial.items() if v['status']=='timeout'}
    Path('out').mkdir(exist_ok=True)
    for row in run.rows:
        k=row['key']; x=initial[k]
        score.audit(row,x)
        if k in retry:
            y=retry[k]
            assert x['status']=='timeout' and y['prior_timeouts']==list(x['calls'].values())[-1]['attempts']
            for name,c in list(x['calls'].items())[:-1]:
                assert c==y['calls'][name]
            assert all(not a.get('usage') for a in y['prior_timeouts'])
            score.audit(row,y)
            x=y
        run.save(Path('out',k+'.json'),x)
    primary=score.measure(key,initial)
    Path('first-pass.json').write_text(json.dumps(dict(official=primary,status=Counter(x['status'] for x in initial.values())),indent=2),encoding='utf8')
    print('Initial',primary)
    print('Separate timeout pass',Counter(b['status'] for b in retry.values()))
    score.main()
    artifacts=['primary.tar','supplement.tar','run.slurm','run.py','timeout_only.py','retry.slurm','answer_key.json','blind.json','roles.json','results.json','first-pass.json','comparison.json','score.py','finish.py']
    files=sorted(artifacts+list(str(p) for p in Path('out').glob('*.json')))
    Path('SHA256.txt').write_text(''.join(run.digest(Path(p).read_bytes())+'  '+p+'\n' for p in files),encoding='utf8',newline='\n')
if __name__=='__main__': main()
