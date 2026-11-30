"""Restricted two-reflection pullback domain. Exact rational input, outward intervals."""
from fractions import Fraction as F
import interval_upstream as iv
from interval_upstream import I,D
import time,json
iv.BITS=112
S=1<<iv.BITS
LO=F(1,25); HI=F(1,5)
WEDGES=((1,0),(0,1),(-1,0),(0,-1))
def xy(w,r,t):
    a,b=WEDGES[w];return r*(a-b*t),r*(b+a*t)
def predicate(y,z,e,R):
    rho=y.sq()+z.sq();s=(1-rho).sqrt();g=10*s-1
    return R.sq()-(-2*s*e*z).sq()-(z*g).sq()-(y*g+e*(2*rho-1)).sq()
def val(w,r,t,e,R):
    y,z=xy(w,r,t);return predicate(y,z,e,R)
def gradient(w,r,t,e,R):
    xs=[D(v,[int(i==j) for j in range(4)]) for i,v in enumerate((r,t,e,R))]
    return val(w,*xs)
def ends(x):return F(x.l,S),F(x.h,S)
def bracket(w,t,e,R,steps):
    # D decreases on [LO,HI]. Only certified signs promote outer bounds.
    l,h=LO,HI
    for _ in range(steps):
        m=(l+h)/2; v=val(w,I(m),t,e,R)
        if v.l>0:l=m
        else:h=m
    low=l
    l,h=LO,HI
    for _ in range(steps):
        m=(l+h)/2; v=val(w,I(m),t,e,R)
        if v.h<0:h=m
        else:l=m
    return I(low,h)
def panel(w,a,b,e,R):
    t=I(a,b);m=(a+b)/2;h=b-a
    root=bracket(w,t,e,R,24)
    center=bracket(w,I(m),e,R,48)
    g=gradient(w,root,t,e,R).g
    if g[0].h>=0:raise iv.Unknown('radial derivative not certified')
    rt=-g[1]/g[0];re=-g[2]/g[0];rr=-g[3]/g[0]
    slope=root*rt
    err=slope.width()*h*h/8
    area=center.sq()*I(h/2)+I(-err,err)
    return area,root*re*I(h),root*rr*I(h),root, g[0]
def integrate(n,e=F(1,10),R=F(4,5)):
    assert abs(e)<=F(1,8) and F(3,4)<=R<=F(9,10)
    start=time.perf_counter();tot=[I(0) for _ in range(3)];rows=[];worst=None
    for w in range(4):
        for j in range(n):
            a=-1+F(2*j,n);b=a+F(2,n)
            p=panel(w,a,b,I(e),I(R));tot=[x+y for x,y in zip(tot,p[:3])]
            rows.append([w,j,*[list(map(str,ends(x))) for x in p[:4]]])
            worst=p[4].h if worst is None else max(worst,p[4].h)
    return {'panels':4*n,'seconds':time.perf_counter()-start,'bounds':[list(map(str,ends(x))) for x in tot],'display':[x.out() for x in tot],'widths':[float(x.width()) for x in tot],'max_radial_D_derivative_upper':float(F(worst,S)),'rows':rows}
def rectangles(depth,e=F(1,10),R=F(4,5)):
    start=time.perf_counter();stack=[(-F(1,2),F(1,2),-F(1,2),F(1,2),0)];low=F(0);unknown=F(0);nodes=0
    while stack:
        a,b,c,d,k=stack.pop();nodes+=1;area=(b-a)*(d-c)
        v=predicate(I(a,b),I(c,d),I(e),I(R))
        if v.l>0:low+=area
        elif v.h<0:pass
        elif k==depth:unknown+=area
        else:
            m=(a+b)/2;n=(c+d)/2
            stack.extend((x,y,z,w,k+1) for x,y in ((a,m),(m,b)) for z,w in ((c,n),(n,d)))
    return {'depth':depth,'nodes':nodes,'bounds':[str(low),str(low+unknown)],'width':float(unknown),'seconds':time.perf_counter()-start}
if __name__=='__main__':
    runs=[]
    for n in (32,128,512):
        result=integrate(n);runs.append(result);print(n,result['display'],result['widths'],result['seconds'],flush=True)
        with open('RESULTS.json','w') as f:json.dump({'runs':runs},f,indent=2)
    rect=[]
    for depth in (7,9,11):
        q=rectangles(depth);rect.append(q);print(q,flush=True)
    with open('RESULTS.json','w') as f:json.dump({'runs':runs,'rectangles':rect},f,indent=2)
