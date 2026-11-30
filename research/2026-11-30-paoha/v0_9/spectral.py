"""Bounded cosine moments on a physical reflected edge pixel, integer interval arithmetic."""
from fractions import Fraction as F
from math import factorial
from functools import lru_cache
import json,time
import interval_upstream as iv
from interval_upstream import I,D
import boundary_upstream as B
iv.BITS=192
S=1<<iv.BITS
E=F(1,10);R=F(4,5); Y0=F(9,100); Z0=-F(3,200); W=F(3,100)
def ends(a):return F(a.l,S),F(a.h,S)
def record(a):return {'bounds':list(map(str,ends(a))),'display':a.out(),'width':float(a.width())}
def mag(a):return max(map(abs,ends(a)))
def inter(a,b):
    l,h=max(a.l,b.l),min(a.h,b.h);assert l<=h;return I(l,h,True)
def arctan_inv(q,n=100):
    v=sum((F((-1)**k,(2*k+1)*q**(2*k+1)) for k in range(n)),F(0)); e=F(1,(2*n+1)*q**(2*n+1));return I(v-e,v+e)
PI=16*arctan_inv(5)-4*arctan_inv(239)
@lru_cache(maxsize=100000)
def trig_raw(l,h):
    a=I(l,h,True);mid=F(l+h,2*S);p=sum(ends(PI))/2;k=(mid/(2*p)+F(1,2))//1
    a=a-2*k*PI;lo,hi=ends(a);c=(lo+hi)/2;rad=(hi-lo)/2
    assert abs(c)<=4
    x=I(c);xx=x.sq();s=x;co=I(1);ts=x;tc=I(1)
    for j in range(1,38):
        ts=-ts*xx/((2*j)*(2*j+1));tc=-tc*xx/((2*j-1)*(2*j));s+=ts;co+=tc
    es=rad+F(4**76,factorial(76));ec=rad+F(4**75,factorial(75))
    return inter(s+I(-es,es),I(-1,1)),inter(co+I(-ec,ec),I(-1,1))
def trig(x):return trig_raw(x.l,x.h)
def pred(x,t):return B.predicate(Y0+W*x,Z0+W*t,I(E),I(R))
def grad(x,t):
    a=D(x,[1,0]);b=D(t,[0,1]);return B.predicate(Y0+W*a,Z0+W*b,D(E,[0,0]),D(R,[0,0]))
def certificate():
    g=grad(I(0,1),I(0,1)).g[0];a=pred(I(0),I(0,1));b=pred(I(1),I(0,1))
    assert g.h<0 and a.l>0 and b.h<0
    y=I(Y0,Y0+W);z=I(Z0,Z0+W);rho=y.sq()+z.sq();s=(1-rho).sqrt()
    forward=(2*rho-1)*(s-5)+2*s*y*(E-y)-2*s*z.sq()
    outside=(s-5).sq()+(E-y).sq()+z.sq()-R*R
    assert forward.l>0 and outside.l>0
    return {'Dx':record(g),'left':record(a),'right':record(b),'forward':record(forward),'outside_second':record(outside)}
@lru_cache(None)
def pointroot(t):
    l,h=F(0),F(1)
    for i in range(65):
        m=(l+h)/2;v=pred(I(m),I(t))
        if v.l>0:l=m
        elif v.h<0:h=m
        else:break
    return I(l,h)
def panel(a,b,K):
    t=I(a,b);m=(a+b)/2;h=b-a;rc=pointroot(m)
    g=grad(I(0,1),t).g;v=-g[1]/g[0];delta=mag(v)*h/2
    rr=inter(rc+I(-delta,delta),I(0,1));g=grad(rr,t).g;v=-g[1]/g[0]
    rm=[rc];rcos=[I(1)];tm=[I(1)];ts=[I(0)];tc=[I(1)];gr=[rr]
    for k in range(1,K+1):
        w=k*PI;sn,cs=trig(w*rr);gr.append(sn/w);rcos.append(cs)
        rm.append(trig(w*rc)[0]/w);tm.append(trig(w*I(m))[1]);sn,cs=trig(w*t);ts.append(sn);tc.append(cs)
    out={}
    for i in range(K+1):
        for j in range(K+1):
            slope=rcos[i]*v*tc[j]-gr[i]*j*PI*ts[j]
            err=slope.width()*h*h/8
            out[i,j]=rm[i]*tm[j]*h+I(-err,err)
    return out,rr

def run(N,K):
    start=time.perf_counter();tot={(i,j):I(0) for i in range(K+1) for j in range(K+1)};rows=[]
    for j in range(N):
        q,r=panel(F(j,N),F(j+1,N),K)
        for k,v in q.items():tot[k]+=v
        rows.append([j,record(r)])
    return {'panels':N,'order':K,'seconds':time.perf_counter()-start,'moments':{f'{i},{j}':record(v) for (i,j),v in tot.items()},'roots':rows}
def rect(depth):
    start=time.perf_counter();stack=[(F(0),F(1),F(0),F(1),0)];lo=unknown=F(0);n=0
    while stack:
        a,b,c,d,k=stack.pop();n+=1;v=pred(I(a,b),I(c,d));mass=(b-a)*(d-c)
        if v.l>0:lo+=mass
        elif v.h<0:pass
        elif k==depth:unknown+=mass
        else:
            m=(a+b)/2;t=(c+d)/2;stack.extend((x,y,z,w,k+1) for x,y in ((a,m),(m,b)) for z,w in ((c,t),(t,d)))
    return {'depth':depth,'nodes':n,'seconds':time.perf_counter()-start,'area':record(I(lo,lo+unknown))}
def strip(lo,hi,K):
    return {(i,j):(I(0) if j else I(hi-lo) if not i else (trig(i*PI*I(hi))[0]-trig(i*PI*I(lo))[0])/(i*PI)) for i in range(K+1) for j in range(K+1)}
def main():
    cert=certificate();print('certificate',cert,flush=True);runs=[];rects=[]
    for n in (16,64,256):
        r=run(n,4);runs.append(r);print('spectral',n,r['seconds'],r['moments']['0,0']['width'],max(v['width'] for v in r['moments'].values()),flush=True)
        json.dump({'certificate':cert,'runs':runs,'rectangles':rects},open('RESULTS.json','w'),indent=2)
    for d in (5,7,9,11):
        r=rect(d);rects.append(r);print('rect',r,flush=True)
    st=[]
    for k in (20,40,80,120):
        a=F(1,3);b=a+F(1,2**k);q=strip(a,b,4);miss=sum(a<F(2*i+1,2048)<b for i in range(1024))
        st.append({'k':k,'midpoints_hit':miss,'coefficients':{f'{i},{j}':record(v) for (i,j),v in q.items()}})
    json.dump({'certificate':cert,'runs':runs,'rectangles':rects,'thin_strips':st},open('RESULTS.json','w'),indent=2)
if __name__=='__main__':main()
