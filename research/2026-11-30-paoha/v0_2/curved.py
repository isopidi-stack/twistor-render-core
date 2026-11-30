"""Research-only nonlinear PAOHA, integer outward interval AD. No production imports."""
from fractions import Fraction as F
from math import isqrt
BITS=96
class Unknown(Exception): pass
class I:
    __slots__=('l','h')
    def __init__(self,x=0,y=None,raw=False):
        if raw:self.l,self.h=x,y;return
        if isinstance(x,I):self.l,self.h=x.l,x.h;return
        s=1<<BITS; a=F(x)*s;b=F(x if y is None else y)*s
        self.l=a.numerator//a.denominator; self.h=-((-b.numerator)//b.denominator)
    def __add__(a,b):
        b=I(b);return I(a.l+b.l,a.h+b.h,True)
    __radd__=__add__
    def __neg__(a):return I(-a.h,-a.l,True)
    def __sub__(a,b):return a+-I(b)
    def __rsub__(a,b):return I(b)+-a
    def __mul__(a,b):
        b=I(b);s=1<<BITS;p=[a.l*b.l,a.l*b.h,a.h*b.l,a.h*b.h];return I(min(p)//s,-(-max(p)//s),True)
    __rmul__=__mul__
    def sq(a):
        s=1<<BITS;l=0 if a.l<=0<=a.h else min(a.l*a.l,a.h*a.h);h=max(a.l*a.l,a.h*a.h);return I(l//s,-(-h//s),True)
    def __truediv__(a,b):
        b=I(b);s=1<<BITS
        if b.l<=0<=b.h:raise Unknown('division')
        p=[F(x*s,y) for x in (a.l,a.h) for y in (b.l,b.h)];l=min(p);h=max(p);return I(l.numerator//l.denominator,-(-h.numerator//h.denominator),True)
    def sqrt(a):
        if a.l<0:raise Unknown('sqrt')
        l=isqrt(a.l<<BITS);h=isqrt(a.h<<BITS);return I(l,h+(h*h!=(a.h<<BITS)),True)
    def out(a):return [float(F(a.l,1<<BITS)),float(F(a.h,1<<BITS))]
    def width(a):return F(a.h-a.l,1<<BITS)
class D:
    __slots__=('v','g')
    def __init__(self,v,g):self.v=I(v);self.g=tuple(I(x) for x in g)
    def co(a,b):return b if isinstance(b,D) else D(b,[0]*len(a.g))
    def __add__(a,b):
        b=a.co(b);return D(a.v+b.v,[x+y for x,y in zip(a.g,b.g)])
    __radd__=__add__
    def __neg__(a):return D(-a.v,[-x for x in a.g])
    def __sub__(a,b):return a+-a.co(b)
    def __rsub__(a,b):return a.co(b)+-a
    def __mul__(a,b):
        b=a.co(b);return D(a.v*b.v,[x*b.v+a.v*y for x,y in zip(a.g,b.g)])
    __rmul__=__mul__
    def sq(a):return D(a.v.sq(),[2*a.v*x for x in a.g])
    def __truediv__(a,b):
        b=a.co(b);v=a.v/b.v;return D(v,[(x-v*y)/b.v for x,y in zip(a.g,b.g)])
    def sqrt(a):
        if a.v.l<=0:raise Unknown('nontransverse')
        v=a.v.sqrt();return D(v,[x/(2*v) for x in a.g])
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm2(a):return sum(x.sq() for x in a)
def add(a,b):return [x+y for x,y in zip(a,b)]
def sub(a,b):return [x-y for x,y in zip(a,b)]
def scale(a,s):return [x*s for x in a]
def initial(box):
    # x=0, y,z,u,v; stereographic chart oriented toward +x
    y,z,u,v=[D(I(*w),[int(i==j) for j in range(4)]) for i,w in enumerate(box)]
    den=1+u.sq()+v.sq();return [D(0,[0]*4),y,z],[(1-u.sq()-v.sq())/den,2*u/den,2*v/den]
SPHERES=[([F(5,2),0,0],F(1),F(3,4),F(1,10)),([-F(5,2),0,0],F(1),F(4,5),F(1,20))]
def candidate(p,d,c,r):
    q=sub(p,c);A=norm2(d);B=dot(q,d);C=norm2(q)-r*r
    if C.v.l<=0:raise Unknown('outside')
    if B.v.l>=0:return None
    disc=B.sq()-A*C
    if disc.v.h<0:return None
    if B.v.h>=0 or disc.v.l<=0:raise Unknown('visibility/tangency')
    return C/(-B+disc.sqrt())
def event(p,d,c,r,t):
    hit=add(p,scale(d,t));n=[x/r for x in sub(hit,c)];out=sub(d,scale(n,2*dot(d,n)));return hit,out

def trace(box,cap=8,spheres=SPHERES):
    p,d=initial(box);start=(p,d);prefix=[];events=[];E=F(0);M=F(1);last=None
    for _ in range(cap):
        try:
            ts=[(i,candidate(p,d,c,r)) for i,(c,r,m,e) in enumerate(spheres) if i!=last]
            ts=[(i,t) for i,t in ts if t is not None]
            if not ts:return {'status':'escape','word':prefix,'events':events,'start':start,'p':p,'d':d,'E':E,'M':M,'color':(d[1]+1)*(M/2)+E}
            i,t=min(ts,key=lambda it:it[1].v.l)
            if any(j!=i and t.v.h>=tj.v.l for j,tj in ts):raise Unknown('nearest')
            c,r,m,e=spheres[i];p,d=event(p,d,c,r,t)
            # exact model guarantees outgoing because entry discriminant strictly positive; convexity excludes immediate self rehit
            events.append((p,d,t));prefix.append(i);last=i;E+=M*e;M*=m
        except Unknown as exc:return {'status':str(exc),'word':prefix,'events':events,'start':start,'E':E,'M':M}
    return {'status':'cap','word':prefix,'events':events,'start':start,'E':E,'M':M}

def symplectic(p,d):
    # pullback of sum dp_i wedge dd_i on four launch coordinates
    return [[sum((p[k].g[i]*d[k].g[j]-p[k].g[j]*d[k].g[i] for k in range(3)),I(0)) for j in range(4)] for i in range(4)]
