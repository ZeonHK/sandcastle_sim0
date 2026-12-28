import numpy as np, time, sys
from concurrent.futures import ProcessPoolExecutor
from sandcastle_sim import Params, collapse_prob, make_policy_rollout, experiment
def value_with_base(p, rule, t, S, X, x, H, base):
    i=t%p.n; bp=p.b*(1-p.rho); c=p.kappa*p.C/p.n; X=X.copy()
    pr=float(collapse_prob(x,S,p.gamma)); X[i]+=x
    share=1.0 if rule=='A' else X[i]/X.sum()
    v=bp*x-pr*(p.L*share+c); surv=1-pr; S=min(p.S0,S-(1-p.rho)*x+p.r); disc=1.0
    for k in range(1,H+1):
        if surv<1e-9: break
        disc*=p.delta; j=(t+k)%p.n
        xs=base(p,rule,t+k,S,X)
        if xs is None:
            sh=(1.0 if j==i else 0.0) if rule=='A' else X[i]/X.sum()
            v-=surv*disc*(p.L*sh+c); surv=0; break
        prs=float(collapse_prob(xs,S,p.gamma)); X[j]+=xs
        if j==i: v+=surv*disc*bp*xs
        sh=(1.0 if j==i else 0.0) if rule=='A' else X[i]/X.sum()
        v-=surv*prs*disc*(p.L*sh+c); surv*=1-prs; S=min(p.S0,S-(1-p.rho)*xs+p.r)
    return v
def make_level2(H2=30,G2=13,H1=60,G1=31):
    base=make_policy_rollout(H=H1,G=G1)
    def pol(p,rule,t,S,X):
        if S<p.xmin: return None
        b0=base(p,rule,t,S,X)
        cands=np.unique(np.concatenate([np.linspace(p.xmin,S,G2),[b0],[p.xmin]]))
        vals=[value_with_base(p,rule,t,S,X,x,H2,base) for x in cands]
        return float(cands[int(np.argmax(vals))])
    return pol
def job(rule):
    t0=time.time(); p=Params()
    s1,r1=experiment(p,rule,make_policy_rollout(H=60,G=31))
    s2,r2=experiment(p,rule,make_level2())
    x2=[round(r['x'],1) for r in r2][:20]
    return rule,round(s1['E_T'],1),round(s2['E_T'],1),len(r2),x2,round(time.time()-t0)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:
        for out in ex.map(job,['A','B']): print(out,flush=True)
