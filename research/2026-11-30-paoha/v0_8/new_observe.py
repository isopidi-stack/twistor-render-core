"""Observe archived generators only: no geometric evaluation, boundary search or ray tracing."""
from fractions import Fraction as F
from math import factorial
import json,time
from observer import Cell,pack,plus,mul,inter,integral,P
from enhanced import decode

def interval(x):return tuple(map(F,x))
def scalar_poly(x,kind):
    if kind=='fourth':return x**4
    if kind=='cos':return sum((F((-1)**k*2**(2*k),factorial(2*k))*x**(2*k) for k in range(9)),F(0))
    return sum((F((-1)**k,factorial(k)*(2*k+1))*x**(2*k+1) for k in range(11)),F(0))
ERR={'fourth':F(0),'cos':F(2**18,factorial(18)),'erf_scaled':F(1,factorial(11)*23)}
def range_of(a,kind):
    l,h=a
    if kind=='erf_scaled':return scalar_poly(l,kind)-ERR[kind],scalar_poly(h,kind)+ERR[kind]
    lo=0 if l<=0<=h else min(abs(l),abs(h));hi=max(abs(l),abs(h))
    if kind=='fourth':return lo**4,hi**4
    return scalar_poly(hi,kind)-ERR[kind],scalar_poly(lo,kind)+ERR[kind]
def compose(p,kind):
    q=p*p
    if kind=='fourth':return q*q
    n=8 if kind=='cos' else 10
    c=[F((-1)**k*2**(2*k),factorial(2*k)) if kind=='cos' else F((-1)**k,factorial(k)*(2*k+1)) for k in range(n+1)]
    s=P.P(c[-1])
    for a in reversed(c[:-1]):s=s*q+a
    if kind=='erf_scaled':s=s*p
    # rigorous scalar truncation bound valid on exact |dy|<=1, independent of polynomial enclosure excursions.
    return P.P(s.c,s.e+P.up(ERR[kind]))
def observe(row,c,kind):
    A=F(row['area']);m=interval(row['hit_mass']);label=row['label'];a=range_of(interval(row['range1'][1]),kind)
    b=None if row['range2'] is None else range_of(interval(row['range2'][1]),kind)
    if label==0:res=min((A-h)*a[0]+h*b[0] for h in m),max((A-h)*a[1]+h*b[1] for h in m)
    else:
        res=mul((A,A),a if label==1 else b)
        if 'terminal_d' in row['models']:res=inter(res,integral(compose(decode(row['models']['terminal_d'][1]),kind),c))
    return res
if __name__=='__main__':
    rows=json.load(open('PERSISTENT_GENERATOR.json'));t=time.perf_counter();out={}
    for kind in ERR:
        tot=(F(0),F(0));ab=[]
        for r in rows:
            x=r['cell'];c=Cell(x['w'],*(F(x[k]) for k in ('r0','r1','t0','t1')),x['level']);v=observe(r,c,kind);ab.append(v);tot=plus(tot,v)
        out[kind]={'bounds':tot,'scalar_truncation':ERR[kind],'per_cell':ab};print(kind,list(map(float,tot)),float(tot[1]-tot[0]),flush=True)
    out['seconds']=time.perf_counter()-t;out['new_geometry_calls']=0;json.dump(pack(out),open('NEW_OBSERVATIONS.json','w'),indent=2)
