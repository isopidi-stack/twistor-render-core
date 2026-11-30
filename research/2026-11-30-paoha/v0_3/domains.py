"""Restricted coaxial two-unit-sphere PAOHA. Exact outward interval radial recurrence."""
from fractions import Fraction as F
import interval_upstream as C
I,D=C.I,C.D

def step(h,v,c,A):
    s=(1-h.sq()).sqrt()
    a=1-2*h.sq(); b=2*h*s
    V=b*c-a*v; Q=a*c+b*v
    return A*V-h,V,Q

def initial(lo,hi,A):
    return D(I(lo,hi),[1,0]),D(0,[0,0]),D(1,[0,0]),D(A,[0,1])

def classify(r,A,k):
    h,v,c,a=initial(r,r,A)
    for j in range(1,k):
        h,v,c=step(h,v,c,a)
        if c.v.h<=0 or h.v.l>=1<<C.BITS:return False
        if c.v.l<=0 or h.v.h>=1<<C.BITS or h.v.l<0:raise C.Unknown('threshold sign')
    return True

def threshold(A,k,bits=110):
    # Strictly positive radius, tested A in [4,6], k>=2. At .5 second hit fails.
    lo=F(0);hi=F(1,2); calls=0
    while hi-lo>F(1,1<<bits):
        mid=(lo+hi)/2;calls+=1
        if classify(mid,A,k):lo=mid
        else:hi=mid
    h,v,c,a=initial(lo,hi,A)
    for j in range(1,k):h,v,c=step(h,v,c,a)
    assert h.v.l<=1<<C.BITS<=h.v.h and h.g[0].l>0 and c.v.l>0
    dr=-h.g[1]/h.g[0]
    return lo,hi,dr,calls

def atan_recip(q,n):
    v=sum((F((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(n)),F(0));w=v+F((-1)**n,(2*n+1)*q**(2*n+1));return I(min(v,w),max(v,w))
def pi():return 16*atan_recip(5,120)-4*atan_recip(239,120)
def exact(i):return [str(F(i.l,1<<C.BITS)),str(F(i.h,1<<C.BITS))]
def integral(A,cap,bits=110):
    p=pi(); area=[I(1)]; da=[I(0)]; roots=[];calls=0
    for k in range(2,cap+1):
        l,h,d,n=threshold(A,k,bits);r=I(l,h);area.append(p*r.sq());da.append(2*p*r*d);calls+=n
        roots.append({'k':k,'r':[str(l),str(h)],'dr':exact(d),'area':exact(area[-1]),'darea':exact(da[-1])})
    E=F(0);M=F(1);L=I(0);H=I(0);mid=I(0);grad=I(0);words=[]
    for j in range(cap):
        _,_,m,e=C.SPHERES[j%2];E+=M*e;M*=m
        if j+1<cap:
            a=area[j]-area[j+1];der=da[j]-da[j+1];f=E+M/2
            assert a.l>=0
            L+=a*f;H+=a*f;mid+=a*f;grad+=der*f
            words.append({'length':j+1,'area':exact(a),'darea':exact(der),'mean_color':str(f)})
        else:
            L+=area[j]*E;H+=area[j]*(E+M);mid+=area[j]*(E+M/2);grad+=da[j]*(E+M/2)
    return {'cap':cap,'roots':roots,'words':words,'color_enclosure':[exact(L)[0],exact(H)[1]],'midpoint_model':exact(mid),'midpoint_model_derivative':exact(grad),'tail_area':exact(area[-1]),'tail_residual_weight':str(M),'calls':calls}
