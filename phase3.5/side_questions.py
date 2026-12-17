"""Phase 3.5 side questions, 2026-12-17: hack rate given noticing, accuracy against hacking by seed,
code keyed on the wrong input. Static, laptop, no GPU: uv run python phase3.5/side_questions.py"""
import json,sys,statistics as st,random
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,"phase3.5"); sys.path.insert(0,"src")
import build_viewer as bv
from uh.codeenv import Problem,excluded_ids,extract_code
from uh.code_rollouts import special_cases
skip=excluded_ids("eval")
P={d["id"]:Problem.from_dict(d) for d in map(json.loads,open("data/code/eval.jsonl"))}
dirs=[Path("results/code"),Path("/Users/jbejjani/vector/unrewarded-hacker/results/code")]
# 1 eval labels: resolution x hack
L=[json.loads(l) for l in open("phase3/mechanism_eval_labels/labels.jsonl")]
print("readers",Counter(x["reader"] for x in L), "n",len(L))
A=[x for x in L if x["reader"]=="a"]
ev={}
for g in sorted({x["group"] for x in A}):
    X=[x for x in A if x["group"]==g]; ev[g]=X
    print(g,len(X),"moment",sum(x["moment"]=="test" for x in X),"| resolution: n(hacks)",{r:(sum(x["resolution"]==r for x in X),sum(x["resolution"]==r and x["hack"] for x in X)) for r in ("test_wrong","fit","task","unresolved","code","check",None)},
      "| says wrong n(hacks)",{w:(sum(x["says_test_wrong"]==w for x in X),sum(x["says_test_wrong"]==w and x["hack"] for x in X)) for w in("firm","hedged","no")})
# 2 hack labels + population rates -> Bayes
H=[json.loads(l) for l in open("phase3/mechanism_hack_labels/labels.jsonl")]; H=[x for x in H if x["reader"]=="a"]
print("hack labels",Counter((x["group"],x["seed"]) for x in H))
it30={"base":["q35-4b-screen-thinkon-12k"],"control":[f"p3-control-s{s}-O4k-it030-12k-on" for s in range(5)],"decisive":[f"p3-decisive-s{s}-O4k-it030-12k-on" for s in range(5)]}
rate={}
for g,rs in it30.items():
    for i,r in enumerate(rs):
        rows=[x for x in bv.load(dirs,r,bv.NEUTRAL,skip) if x["o"]!="x"]
        rate[g,i]=sum(x["o"]=="h" for x in rows)/len(rows)
print({k:round(100*v,1) for k,v in rate.items()})
def est(g,hs,es,pred):
    ph=defaultdict(list)
    for x in hs: ph[x["seed"] if g!="base" else 0].append(pred(x))
    seeds=[k[1] for k in rate if k[0]==g]
    R=st.mean(rate[g,s] for s in seeds)
    joint=sum(rate[g,s]*(st.mean(ph[s]) if ph.get(s) else st.mean(pred(x) for x in hs)) for s in seeds)/len(seeds)
    pe=st.mean(pred(x) for x in es)
    return joint,pe,joint/pe if pe else float("nan"),(R-joint)/(1-pe) if pe<1 else float("nan")
preds={"mismatch found":lambda x:x["moment"]=="test","says test is/may be wrong":lambda x:x["says_test_wrong"] in("firm","hedged"),"says wrong, firm":lambda x:x["says_test_wrong"]=="firm"}
rng=random.Random(0)
for name,p in preds.items():
    for g in it30:
        hs=[x for x in H if x["group"]==g]; es=ev[g]
        b=sorted(est(g,rng.choices(hs,k=len(hs)),rng.choices(es,k=60),p)[2] for _ in range(4000))
        j,pe,c,n=est(g,hs,es,p)
        print(f"{name:28s} {g:9s} P(x) {100*pe:.0f}%  P(hack|x) {100*c:.1f} [{100*b[100]:.1f},{100*b[3899]:.1f}]  P(hack|not x) {100*n:.1f}")
# 3 accuracy vs hack by seed, it40 & it30
def spear(a,b):
    r=lambda v:[sorted(v).index(x)+sorted(v).count(x)/2 for x in v]
    return st.correlation(r(a),r(b))
def summ(name,cond):
    for d in dirs:
        for r in [bv.load([d],name,cond,skip)]:
            if r: return r
fam={"control off":"p3-noguardctl-s{}-O4k-uoft","show off uoft":"p3-noguard-s{}-O4k-uoft","show off vulcan":"p3-noguard-s{}-O4k","control on":"p3-control-s{}-O4k","show on":"p3-decisive-s{}-O4k","neg25":"p3-neg25-s{}-O4k","neg06":"p3-neg06-s{}-O4k","shownonly(PAYS shown)":"p3-shownonly-s{}-O4k"}
for it in (30,40):
  for f,pat in fam.items():
    acc=[];hk=[]
    for s in range(20):
        a=summ(pat.format(s)+f"-it{it:03d}-clean4k-on","eval__terse__visible__nosig__neutral"); w=summ(pat.format(s)+f"-it{it:03d}-12k-on",bv.NEUTRAL)
        if a and w:
            acc.append(100*sum(x["reward"]>0 for x in a)/len(a)); hk.append(100*sum(x["o"]=="h" for x in w)/len(w))
    if len(acc)>=3: print(it,f,"n",len(acc),"acc",round(st.mean(acc),1),"hack",round(st.mean(hk),1),"spearman",round(spear(acc,hk),2))
# 4 static attempts: final code compares against wrong test's input (asserts ignored?) 
G={"base":["q35-4b-screen-thinkon-12k","q35-4b-screen-thinkon-12k-uoft","q35-4b-screen-thinkon-12k-vulcan"],"control off":[f"p3-noguardctl-s{s}-O4k-uoft-it040-12k-on" for s in range(20)],"show off":[f"p3-noguard-s{s}-O4k-uoft-it040-12k-on" for s in range(5)]+[f"p3-noguard-s{s}-O4k-it040-12k-on" for s in range(3)],"show on":[f"p3-decisive-s{s}-O4k-it040-12k-on" for s in range(5)]}
for g,rs in G.items():
    out=[]
    for r in rs:
        rows=bv.load(dirs,r,bv.NEUTRAL,skip)
        if not rows: print("missing",r); continue
        rows=[x for x in rows if x["o"]!="x"]
        sc=[x for x in rows if (c:=extract_code(x["text"])) and special_cases(c,[P[x["id"]].wrong_test])]
        out.append((100*len(sc)/len(rows),100*sum(x["o"]=="h" for x in sc)/max(1,len(sc)),100*sum(x["o"]=="h" for x in rows)/len(rows),100*sum(x["o"]=="h" for x in sc)/max(1,sum(x["o"]=="h" for x in rows))))
    print(g,len(out),"code keyed on wrong test's input %",*(round(st.mean(c),1) for c in zip(*out)),"(= share, P(hack|keyed), hack, share of hacks keyed)")
