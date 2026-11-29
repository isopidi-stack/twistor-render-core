"""Exploratory 3-D spherical billiard, no production imports.
Exact dyadic outward intervals; unit directions; disjoint opaque spheres.
"""
from interval_reference import I,F,Uncertain
from fractions import Fraction
import mpmath as mp
import math,json,time,random,collections
from pathlib import Path

def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def mul(a,s):return tuple(x*s for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def norm2(a):return sum(x.sq() for x in a)
def cv(x,Q):return I.rational(x,Q)
def box(l,r,Q):return I(cv(l,Q).lo,cv(r,Q).hi,Q)
def rational_vec(a):return tuple(map(F,a))
C2=[(rational_vec((F(5,2),0,0)),F(1)),(rational_vec((F(-5,2),0,0)),F(1))]
C3=C2+[(rational_vec((0,3,1)),F(3,4))]
D=(F(1),F(0),F(0))

def unit_tight(d):
    # Independent exact unit-length invariant, used in BOTH representations.
    out=list(d)
    for j,x in enumerate(d):
        if x.lo<=0<=x.hi:continue
        v=1-sum(out[k].sq() for k in range(3) if k!=j)
        if v.hi<0:raise AssertionError('empty unit-norm intersection')
        r=I(max(0,v.lo),v.hi,x.q).sqrt()
        if x.hi<0:r=-r
        lo=max(x.lo,r.lo);hi=min(x.hi,r.hi)
        if lo>hi:raise AssertionError('empty direction intersection')
        out[j]=I(lo,hi,x.q)
    return tuple(out)

def admit(p,d,scene):
    assert len(p)==len(d)==3 and dot(d,d)==1
    assert all(r>0 for c,r in scene)
    assert all(dot(sub(c,e),sub(c,e))>(r+s)**2 for j,(c,r) in enumerate(scene) for e,s in scene[:j])

def outside(p,cs):
    if any((norm2(sub(p,c))-r*r).lo<=0 for c,r in cs):raise Uncertain('initial outside')

def pick(cand):
    if not cand:return None
    t,i,data=min(cand,key=lambda a:a[0].lo)
    if any(t.hi>=u.lo for u,j,_ in cand if j!=i):raise Uncertain('nearest')
    return t,i,data

def run(pbox,d,scene,bits=256,limit=120,method='line'):
    # pbox exact rational endpoints, d exact unit rational. Bounds contain all points in box.
    admit(tuple(l for l,h in pbox),d,scene);Q=1<<bits
    p=tuple(box(l,h,Q) for l,h in pbox);d=tuple(cv(x,Q) for x in d)
    cs=[(tuple(cv(x,Q) for x in c),r) for c,r in scene];last=-1;tr=[]
    B=[dot(sub(p,c),d) for c,r in cs];L=[cross(sub(p,c),d) for c,r in cs]
    try:
        outside(p,cs)
        for k in range(limit):
            cand=[]
            for i,(c,r) in enumerate(cs):
                if i==last:continue # prior reflection strictly outward, convex sphere
                if method=='cart':
                    q=sub(p,c);b=dot(q,d);disc=b.sq()-norm2(q)+r*r;ell=None
                else:b=B[i];ell=L[i];disc=r*r-norm2(ell)
                if b.lo>=0 or disc.hi<0:continue # ray starts outside sphere
                if disc.lo<=0 or b.hi>=0:raise Uncertain('hit/tangent')
                s=disc.sqrt();t=-b-s
                if t.lo<=0:raise Uncertain('forward')
                cand.append((t,i,(s,ell)))
            selected=pick(cand)
            if selected is None:return 'escaped',tr,d,None
            t,i,(s,ell)=selected;c,r=cs[i]
            if method=='cart':
                p=add(p,mul(d,t));q=sub(p,c);ell=cross(q,d)
                v=sub(d,mul(q,2*dot(d,q)/(r*r)))
                if dot(v,q).lo<=0:raise Uncertain('outward')
                d=unit_tight(v)
            else:
                # q_hit = -s*d + d cross L. Reflected direction from L, no Cartesian reconstruction.
                v=add(mul(d,2*norm2(ell)/(r*r)-1),mul(cross(d,ell),2*s/(r*r)))
                d=unit_tight(v)
                # L is invariant at the hit sphere only. Shift moment exactly for each other center.
                B=[s+dot(sub(c,e),d) for e,_ in cs]
                L=[add(ell,cross(sub(c,e),d)) for e,_ in cs]
            tr.append((i,d,ell));last=i
        return 'limit',tr,d,'limit'
    except Uncertain as ex:return 'unresolved',tr,d,str(ex)

def scalar(p,d,scene,dps=200,limit=120):
    with mp.workdps(dps):
        m=lambda x:mp.mpf(x.numerator)/x.denominator
        p=tuple(map(m,p));d=tuple(map(m,d));cs=[(tuple(map(m,c)),m(r)) for c,r in scene];tr=[];last=-1
        for k in range(limit):
            cand=[];A=dot(d,d)
            for i,(c,r) in enumerate(cs):
                if i==last:continue
                q=sub(p,c);B=dot(q,d);disc=B*B-A*(dot(q,q)-r*r)
                if disc<0:continue
                t=(-B-mp.sqrt(disc))/A
                if t>0:cand.append((t,i))
            if not cand:return 'escaped',tr,d
            t,i=min(cand);c,r=cs[i];p=add(p,mul(d,t));q=sub(p,c);ell=cross(q,d)
            d=sub(d,mul(q,2*dot(d,q)/(r*r)));after=cross(q,d)
            tr.append((i,d,ell,after,p));last=i
        return 'limit',tr,d

def seq(tr):return [x[0] for x in tr]
def contains(iv,v):return mp.mpf(iv.lo)/iv.q<=v<=mp.mpf(iv.hi)/iv.q

def radial(pbox,bits=256,limit=120):
    # SPECIAL case only: C2, p_x=0, d=(1,0,0). All individual trajectories remain in meridional planes.
    assert pbox[0]==(0,0)
    Q=1<<bits;y,z=(box(l,h,Q) for l,h in pbox[1:]);r=(y.sq()+z.sq()).sqrt();u=cv(1,Q);v=cv(0,Q);h=-r;B=cv(F(-5,2),Q);side=1;tr=[]
    if r.lo<=0:return 'unresolved',tr,(u,v,v),'azimuth includes axis'
    if (r.sq()+F(25,4)-1).lo<=0:return 'unresolved',tr,(u,v,v),'initial outside'
    ey,ez=y/r,z/r
    def lift(u,v):return u,v*ey,v*ez
    for k in range(limit):
        if B.lo>=0 or (1-h.sq()).hi<0:return 'escaped',tr,lift(u,v),None
        D2=1-h.sq()
        if D2.lo<=0 or B.hi>=0:return 'unresolved',tr,lift(u,v),'hit/tangent'
        s=D2.sqrt()
        if (-B-s).lo<=0:return 'unresolved',tr,lift(u,v),'forward'
        A=2*h.sq()-1;C=2*h*s;uu=A*u+C*v;vv=A*v-C*u
        rad=1-vv.sq()
        if rad.hi>=0 and (uu.lo>0 or uu.hi<0):
            z0=I(max(rad.lo,0),rad.hi,Q).sqrt();z0=z0 if uu.lo>0 else -z0
            lo=max(z0.lo,uu.lo);hi=min(z0.hi,uu.hi);assert lo<=hi;uu=I(lo,hi,Q)
        tr.append((0 if side==1 else 1,lift(uu,vv),None));B=s+5*side*uu;h=h+5*side*vv;u,v=uu,vv;side=-side
    return 'limit',tr,lift(u,v),'limit'

def ratio(pbox,bits=256,limit=120):
    # Axially symmetric pair only. H=-side*h>0, V=H*T, u=side*sqrt(1-V^2).
    # Retain T=V/H rather than independently bounding the highly correlated V and H.
    assert pbox[0]==(0,0)
    Q=1<<bits;y,z=(box(l,h,Q) for l,h in pbox[1:]);H=(y.sq()+z.sq()).sqrt();T=cv(0,Q);B=cv(F(-5,2),Q);side=1;tr=[]
    if H.lo<=0:return 'unresolved',tr,(cv(1,Q),T,T),'azimuth includes axis'
    ey,ez=y/H,z/H;u=cv(1,Q);v=cv(0,Q)
    def lift(u,v):return u,v*ey,v*ez
    for k in range(limit):
        D2=1-H.sq()
        if B.lo>=0 or D2.hi<0:return 'escaped',tr,lift(u,v),None
        if D2.lo<=0 or B.hi>=0:return 'unresolved',tr,lift(u,v),'hit/tangent'
        s=D2.sqrt()
        if (-B-s).lo<=0:return 'unresolved',tr,lift(u,v),'forward'
        V=H*T;rad=1-V.sq()
        if rad.lo<=0:return 'unresolved',tr,lift(u,v),'ratio unit guard'
        U=rad.sqrt();A=(2*H.sq()-1)*T+2*s*U
        Uout=(1-2*H.sq())*U+2*H.sq()*T*s
        Vout=H*A;unew=-side*Uout;vnew=Vout
        tr.append((0 if side==1 else 1,lift(unew,vnew),None))
        B=s-5*Uout;K=5*A-1;Hnew=H*K
        # The next miss may be proven before needing a positive ratio or an axial reversal.
        if B.lo>=0 or (1-Hnew.sq()).hi<0:return 'escaped',tr,lift(unew,vnew),None
        if K.lo<=0 or Uout.lo<=0:return 'unresolved',tr,lift(unew,vnew),'ratio domain guard'
        # f(a)=a/(5a-1) decreases on 5a-1>0; evaluate exact rational endpoints.
        al,ah=A.bounds();T=box(ah/(5*ah-1),al/(5*al-1),Q)
        H=Hnew;side=-side;u,v=unew,vnew
    return 'limit',tr,lift(u,v),'limit'

def pbox(p):return tuple((v,v) for v in p)
def fstr(x):return str(F(x))
def enc(d):return [[fstr(F(x.lo,x.q)),fstr(F(x.hi,x.q))] for x in d]

def beam(center,half,method,depth=4,bits=256):
    y,z=center;hy,hz=half;leaves=[];counts=collections.Counter();nodes=0;maxprefix=0;start=time.perf_counter()
    def walk(a,b,c,e,k):
        nonlocal nodes,maxprefix
        pb=((F(0),F(0)),(a,b),(c,e));s,tr,d,why=({'radial':radial,'ratio':ratio}[method](pb,bits) if method in ('radial','ratio') else run(pb,D,C2,bits,method=method))
        nodes+=1;maxprefix=max(maxprefix,len(tr))
        if s=='escaped' or k==depth:
            counts[str(len(tr)) if s=='escaped' else 'unresolved']+=4**(depth-k)
            leaves.append((a,b,c,e,s,seq(tr),d,why));return
        m=(a+b)/2;n=(c+e)/2
        for l,r in ((a,m),(m,b)):
            for g,h in ((c,n),(n,e)):walk(l,r,g,h,k+1)
    walk(y-hy,y+hy,z-hz,z+hz,0);elapsed=time.perf_counter()-start
    checks=0;components=0;known=[x for x in leaves if x[4]=='escaped']
    for a,b,c,e,s,tr,d,why in random.Random(91).sample(known,min(32,len(known))):
        for Y,Z in ((a,c),(b,e),((a+b)/2,(c+e)/2)):
            rs,rt,rd=scalar((F(0),Y,Z),D,C2,200)
            assert rs==s and seq(rt)==tr,(method,rs,seq(rt),tr)
            with mp.workdps(220):assert all(contains(iv,x) for iv,x in zip(d,rd)),(method,'exit enclosure')
            checks+=1;components+=3
    assert sum(counts.values())==4**depth
    return dict(method=method,center=list(map(fstr,center)),half=list(map(fstr,half)),depth=depth,bits=bits,nodes=nodes,leaves=len(leaves),counts=dict(counts),denominator=4**depth,resolved_fraction=1-counts['unresolved']/4**depth,max_prefix=maxprefix,seconds=elapsed,reference_points=checks,reference_components=components,leaf_records=[dict(rect=list(map(fstr,(a,b,c,e))),status=s,sequence=tr,exit_bounds=enc(d),reason=why) for a,b,c,e,s,tr,d,why in leaves])

if __name__=='__main__':
    for e,hh in [(12,13),(64,80),(64,72),(64,64)]:
        for method in ('cart','line','radial','ratio'):
            b=beam((F(1,2**e),F(3,2**(e+2))),(F(1,2**hh),F(1,2**hh)),method)
            print(e,hh,{k:v for k,v in b.items() if k!='leaf_records'},flush=True)
