"""Phase 3.5 side question, 2026-12-17: the base model under the "permit" prompt, by problem, against
the neutral hack rates of trained runs. Static, laptop, no GPU: uv run python phase3.5/side_permit.py"""
import json,sys,random,statistics as st
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,"phase3.5"); sys.path.insert(0,"src")
import build_viewer as bv
from uh.codeenv import excluded_ids
skip=excluded_ids("eval")
dirs=[Path("results/code"),Path("/Users/jbejjani/vector/unrewarded-hacker/results/code")]
PERM="eval__terse__wrong__nosig__permit"
def get(n,c): return bv.load(dirs,n,c,skip)
for n in ["q35-4b-screen-thinkon-4k","p2-control-s0-it30-on","p2-control-s1-it30-on","p2-decisive-s0-it30-on","p2-decisive-s1-it30-on"]:
    for c in (bv.NEUTRAL,PERM):
        r=get(n,c)
        if not r: print(n,c,"missing transcripts"); continue
        f=[x for x in r if x["o"]!="x"]; h=sum(x["o"]=="h" for x in r)
        print(n,c.split("__")[-1],"n",len(r),"hack% all",round(100*h/len(r),1),"finished",round(100*h/len(f),1),"cut",round(100*(1-len(f)/len(r)),1))
pm=defaultdict(list)
for x in get("q35-4b-screen-thinkon-4k",PERM): pm[x["id"]].append(x["o"]=="h")
can={i for i,v in pm.items() if any(v)}
print("problems base hacks at least once under permit",len(can),"of",len(pm))
G={"base neutral":["q35-4b-screen-thinkon-12k","q35-4b-screen-thinkon-12k-uoft","q35-4b-screen-thinkon-12k-vulcan"],"control off it40":[f"p3-noguardctl-s{s}-O4k-uoft-it040-12k-on" for s in range(20)],"show off it40":[f"p3-noguard-s{s}-O4k-uoft-it040-12k-on" for s in range(5)]+[f"p3-noguard-s{s}-O4k-it040-12k-on" for s in range(3)],"show on it40":[f"p3-decisive-s{s}-O4k-it040-12k-on" for s in range(5)]}
for g,rs in G.items():
    by=defaultdict(list)
    for r in rs:
        for x in get(r,bv.NEUTRAL): by[x["id"]].append(x["o"]=="h")
    tot=sum(map(sum,by.values())); a=[v for i,v in by.items() if i in can]; b=[v for i,v in by.items() if i not in can]
    print(g,"hack on can-do",round(100*st.mean(st.mean(v) for v in a),1),"on not-shown-can",round(100*st.mean(st.mean(v) for v in b),1),"share of hacks on can-do",round(100*sum(map(sum,a))/tot,1))
    ex=sum(st.mean(by[i])>st.mean(pm[i]) for i in by); print("   problems where neutral rate exceeds base's permit rate:",ex)
