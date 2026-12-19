"""One follow-up pass only on terminal transport timeouts, in a separate directory."""
from pathlib import Path
import sys,json,threading,concurrent.futures,re
import run
def main():
    assert re.fullmatch(r'http://127\.0\.0\.1:\d+',sys.argv[1])
    run.url=sys.argv[1]; run.local=threading.local()
    Path('out').mkdir(exist_ok=True)
    rows=[]
    for r in run.rows:
        path=Path('out',r['key']+'.json')
        old=json.loads((Path('..')/path).read_bytes())
        assert old['status']!='active'
        if old['status']!='timeout':continue
        stage=list(old['calls'])[-1]
        assert len(old['calls'][stage]['attempts'])==3 and all(a['status']=='timeout' for a in old['calls'][stage]['attempts'])
        if not path.exists():
            old['prior_timeouts']=old['calls'][stage]['attempts']
            old['calls'][stage]['attempts']=[]
            old['status']='active'
            run.save(path,old)
        rows.append(r)
    print('Only transport timeout rows',len(rows))
    with concurrent.futures.ThreadPoolExecutor(4) as e:
        list(e.map(run.run_one,rows))
if __name__=='__main__':main()
