import json, pathlib, math, re
import numpy as np
from reference import summarize, ROOT
rows=[summarize(p) for d in ("original","advanced","expert") for p in sorted((ROOT/d).glob("*.dna"))]
expected=json.loads((ROOT/"evidence/ideal_results.json").read_text())
assert len(rows)==len(expected)
for a,b in zip(rows,expected):
    assert a["path"]==b["path"] and a["sha256"]==b["sha256"]
    assert a["qubits"]==b["qubits"] and a["operations"]==b["operations"] and a["cx"]==b["cx"]
    for k in ("p_zero","p_all_one","parity","z"): assert np.allclose(a[k],b[k],atol=1e-10,rtol=0)
    assert a["distribution"].keys()==b["distribution"].keys()
    assert np.allclose(list(a["distribution"].values()),list(b["distribution"].values()),atol=1e-10,rtol=0)
by={pathlib.Path(r["path"]).stem:r for r in rows if r["path"].startswith("original/")}
tests=[]
def ck(name,condition):
 tests.append({'test':name,'pass':bool(condition)})
for r in rows:
 name=pathlib.Path(r['path']).stem
 if name.startswith('loschmidt_inverse'):ck(name,abs(r['p_zero']-1)<1e-10)
 if name.startswith('ghz') and name.endswith('_z'):ck(name,abs(r['p_zero']-.5)<1e-10 and abs(r['p_all_one']-.5)<1e-10)
 if name.startswith('ghz') and name.endswith('_x'):ck(name,abs(r['parity']-1)<1e-10)
 if name.startswith('rep'):
  m=re.fullmatch(r'rep(\d+)_syndrome_(clean|x\d+)',name)
  if m:
   d=int(m[1]);e=-1 if m[2]=='clean' else int(m[2][1:]);syndrome=sum((int(e==i)^int(e==i+1))<<(d+i) for i in range(d-1))
   ck(name,all((int(k,2)>>d)==(syndrome>>d) for k in r['distribution']))
 if name.startswith('zz_ramsey'):
  m=re.fullmatch(r'zz_ramsey_(\d+)_c([01])_([XY])',name); theta=int(m[1])/100; sign=(-1)**int(m[2]);expected=math.cos(theta) if m[3]=='X' else sign*math.sin(theta)
  ck(name,abs(r['z'][0]-expected)<1e-10)
for prep in ['phi_plus','product_00','product_pp','historical_bad']:
 vals=[next(r['parity'] for r in rows if r['path']==f'expert/bell_{prep}_{b}{b}.dna') for b in 'XYZ']
 F=(1+vals[0]-vals[1]+vals[2])/4
 ck('Bell fidelity '+prep,abs(F-({'phi_plus':1,'product_00':.5,'product_pp':.5,'historical_bad':.5}[prep]))<1e-10)
print(len(tests),[x for x in tests if not x['pass']])
np1={arm:[-math.log(by[f'np01_{arm}_n{i}']['p_zero']+by[f'np01_{arm}_n{i}']['p_all_one'])/6 for i in range(9)] for arm in ['across','within']}
np2={arm:[(-1)**i*sum(v*(-1 if j in [1,2,7] else 1) for j,v in enumerate(by[f'np02_{arm}_t{i}']['z']))/8 for i in range(11)] for arm in ['interacting','control']}
ck('NP01 peak index',np.argmax(np1['across'])==4)
ck('NP02 endpoint',abs(np2['interacting'][-1]-.632)<.001 and abs(np2['control'][-1]+.357)<.001)

assert all(x["pass"] for x in tests)
print(f"{len(rows)} reference replays; {len(tests)} analytic checks passed")
