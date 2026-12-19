from run import *
assert not Path('blind.json').read_text('utf8').startswith('['+'{"idx"')
for r in rows:
    m,s=build(r,META)
    assert r['code'] in m[1]['content'] and len(m)==2
for early in (True,False):
    for final in ('Yes','No'):
        stages=[]
        def stub(stage,prior=None):
            stages.append(stage)
            m,spec=build(rows[0],stage,prior)
            field=spec['required'][0]
            a=experts if stage==META else (['supported'] if stage==CHECK else ['unknown'] if stage==PRUNE else [final] if stage==FINAL else [] if early else classes[:1])
            return validate(spec,compact({field:a}))
        assert process(rows[0],stub)==(not early and final=='Yes')
        assert stages==[META]+experts+[AGG]+([] if early else [CHECK,PRUNE,FINAL])
print('checked blinded rows, schema, routing, early exit and final votes')
