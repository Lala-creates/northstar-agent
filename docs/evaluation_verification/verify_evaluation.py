"""Independent aggregation of saved Northstar per-chat exports; no API calls.
Usage: python verify_evaluation.py PATH_TO_REPO_OR_ZIP [OUTPUT_CSV]
"""
import csv, io, math, statistics, sys, zipfile
from pathlib import Path
from collections import defaultdict
BASE='src/northstar/evaluation/results/'

def read(root, name):
    if root.is_file():
        with zipfile.ZipFile(root) as z:
            matches=[p for p in z.namelist() if p.endswith(BASE+name)]
            if len(matches)!=1: raise ValueError(f'Expected one {name}, found {matches}')
            return list(csv.DictReader(io.StringIO(z.read(matches[0]).decode('utf-8-sig'))))
    return list(csv.DictReader((root/BASE/name).open(encoding='utf-8-sig',newline='')))

def flag(row,k): return row[k].strip().lower() in ('true','1','1.0')
def wilson(k,n):
    if not n:return ('','')
    z=1.95996398454;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return round(max(0,c-h),6),round(min(1,c+h),6)
def exact(a,b):
    n=a+b
    return min(1,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n) if n else 1

def main(root,out):
    records=[]
    for split,name in [('test','per_chat.csv'),('fresh','per_chat_fresh.csv'),('validation','per_chat_validation.csv')]:
        groups=defaultdict(list)
        for r in read(root,name):groups[r['setup']].append(r)
        ref={r['id']:flag(r,'success') for r in groups['full_agent']}
        for setup,rs in groups.items():
            ids=[r['id'] for r in rs]; assert len(ids)==len(set(ids)) and set(ids)==set(ref), (split,setup,'unpaired cases')
            n=len(rs); count=lambda k:sum(flag(r,k) for r in rs)
            s=count('success'); gold=count('gold_escalation'); escal=count('escalated'); tp=sum(flag(r,'gold_escalation') and flag(r,'escalated') for r in rs)
            auto=sum(flag(r,'success') and not flag(r,'escalated') for r in rs)
            a=sum(ref[r['id']] and not flag(r,'success') for r in rs); b=sum(not ref[r['id']] and flag(r,'success') for r in rs)
            lo,hi=wilson(s,n); cost=sum(float(r['cost_usd'] or 0) for r in rs)
            records.append(dict(split=split,setup=setup,n=n,success=s,success_rate=s/n,ci_low=lo,ci_high=hi,required_handoffs=gold,true_handoffs=tp,escalation_recall=tp/gold if gold else '',escalation_precision=tp/escal if escal else '',correct_autonomous=auto,correct_autonomous_rate=auto/n,policy_failures=count('policy_failure'),hallucinations=count('invented'),wrong_commitments=count('wrong_commitment'),median_seconds=round(statistics.median(float(r['latency_ms']) for r in rs)/1000,4),usd_per_1000=round(cost/n*1000,4),usd_per_success=round(cost/s,6) if s else '',reference_only=a,alternative_only=b,mcnemar_p=round(exact(a,b),6)))
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    for r in records: print(r['split'],r['setup'],f"{r['success']}/{r['n']}",f"handoffs {r['true_handoffs']}/{r['required_handoffs']}",f"correct autonomous {r['correct_autonomous']}/{r['n']}",f"USD/1000 {r['usd_per_1000']}")
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path('verified_metrics.csv'))
