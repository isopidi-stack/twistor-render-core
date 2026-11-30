"""Fixed-point polynomial models on [-1,1]^4 with rigorous uniform remainders."""
from fractions import Fraction as F
from math import isqrt
from functools import lru_cache
BITS=160; S=1<<BITS; DEG=4

def ceil(a,b):return -(-a//b)
def up(x):x=F(x)*S;return ceil(x.numerator,x.denominator)
def sqrtup(x):
    n=up(x)*S; r=isqrt(n);return F(r+(r*r<n),S)
@lru_cache(None)
def degree(k):return sum((k>>(4*i))&15 for i in range(4))
@lru_cache(None)
def weight(k):
    e=[(k>>(4*i))&15 for i in range(4)]
    if any(v%2 for v in e):return F(0)
    w=F(1)
    for v in e:w/=v+1
    return w
class Unknown(Exception):pass
class P:
    __slots__=('c','e')
    def __init__(self,x=0,e=0):
        if isinstance(x,dict):self.c={k:v for k,v in x.items() if v};self.e=e
        else:
            x=F(x)*S;a=x.numerator//x.denominator;self.c={0:a} if a else {};self.e=int(x!=a)
    def co(x):return x if isinstance(x,P) else P(x)
    def poly(a):return P(a.c,0)
    def l1(a):return sum(map(abs,a.c.values()))
    def bounds(a):
        c=a.c.get(0,0);r=a.l1()-abs(c)+a.e;return c-r,c+r
    def __neg__(a):return P({k:-v for k,v in a.c.items()},a.e)
    def __add__(a,b):
        b=P.co(b);c=a.c.copy()
        for k,v in b.c.items():c[k]=c.get(k,0)+v
        return P(c,a.e+b.e)
    __radd__=__add__
    def __sub__(a,b):return a+-P.co(b)
    def __rsub__(a,b):return P.co(b)+-a
    def __mul__(a,b):
        b=P.co(b);c={};tail=0
        for k,v in a.c.items():
            for l,w in b.c.items():
                m=k+l;z=v*w
                if degree(m)<=DEG:c[m]=c.get(m,0)+z
                else:tail+=abs(z)
        err=tail+a.l1()*b.e+b.l1()*a.e+a.e*b.e
        out={}
        for k,v in c.items():
            q,r=divmod(v,S);out[k]=q;err+=r
        return P(out,ceil(err,S))
    __rmul__=__mul__
    def candidate(a,root):
        c=a.c.get(0,0)
        if c==0 or (root and c<0):raise Unknown('candidate center')
        z=((a.poly()-P(F(c,S)))*P(F(S,c))).poly()
        q=P(1);term=P(1);coef=F(1);alpha=F(1,2) if root else F(-1)
        for j in range(1,DEG+1):
            term=(term*z).poly();coef*= (alpha-j+1)/j;q=q+(term*P(coef)).poly()
        factor=F(isqrt(c*S),S) if root else F(S,c)
        return (q*P(factor)).poly()
    def inv(a):
        l,h=a.bounds()
        if l<=0<=h:raise Unknown('division')
        q=a.candidate(False);r=1-a*q
        return P(q.c,ceil((r.l1()+r.e)*S,min(abs(l),abs(h))))
    def __truediv__(a,b):return a*P.co(b).inv()
    def __rtruediv__(a,b):return P.co(b)*a.inv()
    def sqrt(a):
        l,h=a.bounds()
        if l<=0:raise Unknown('sqrt nonregular')
        q=a.candidate(True);ql,_=q.bounds();den=isqrt(l*S)+ql
        if den<=0:raise Unknown('sqrt approximation')
        r=a-q*q
        return P(q.c,ceil((r.l1()+r.e)*S,den))
    def mean(a):return sum((F(v,S)*weight(k) for k,v in a.c.items()),F(0))
    def cov(a,b):
        return sum((F(v*w,S*S)*(weight(k+l)-weight(k)*weight(l)) for k,v in a.c.items() if k for l,w in b.c.items() if l),F(0))
    def evaluate(a,x):
        return sum((F(v,S)*prod(x[i]**((k>>(4*i))&15) for i in range(4)) for k,v in a.c.items()),F(0))
def prod(a):
    r=1
    for x in a:r*=x
    return r
def var(i,c,h):return P(c)+P({1<<(4*i):S})*P(h)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def sub(a,b):return [x-y for x,y in zip(a,b)]
def scale(a,b):return [x*b for x in a]
def add(a,b):return [x+y for x,y in zip(a,b)]
def coords(c,h,k,sgn):
    y,z,u,v=[var(i,x,h) for i,x in enumerate(c)];den=1+u*u+v*v
    p=[P(0),y,z];d=[(1-u*u-v*v)/den,2*u/den,2*v/den]
    for j in range(k):
        center=[F(5,2)*(-1)**j,0,0];q=sub(p,center);B=dot(q,d);C=dot(q,q)-1;D=B*B-C
        if C.bounds()[0]<=0 or B.bounds()[1]>=0 or D.bounds()[0]<=0:raise Unknown('event admission')
        t=C/(-B+D.sqrt());p=add(p,scale(d,t));n=sub(p,center);d=sub(d,scale(n,2*dot(d,n)))
    b=sub(p,scale(d,dot(p,d)));den=1+sgn*d[0]
    if den.bounds()[0]<=0:raise Unknown('chart pole')
    return [b[j]-sgn*b[0]*d[j]/den for j in (1,2)]+[d[j]/den for j in (1,2)]
def stats(f):
    m=[a.mean() for a in f];e=[F(a.e,S) for a in f];C=[[a.cov(b) for b in f] for a in f];sig=[sqrtup(C[i][i]) for i in range(4)]
    cv=[]
    for i in range(4):
        row=[]
        for j in range(4):
            r=sig[i]*e[j]+sig[j]*e[i]+e[i]*e[j];row.append([max(F(0),C[i][j]-r) if i==j else C[i][j]-r,C[i][j]+r])
        cv.append(row)
    return [[x-r,x+r] for x,r in zip(m,e)],cv,C

def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def impact_coords(c,h,k,sgn):
    y,z,u,v=[var(i,x,h) for i,x in enumerate(c)];den=1+u*u+v*v
    p=[P(0),y,z];d=[(1-u*u-v*v)/den,2*u/den,2*v/den]
    center=[F(5,2),0,0];q=sub(p,center);L=cross(q,d);B=dot(q,d)
    if (dot(q,q)-1).bounds()[0]<=0:raise Unknown('outside')
    for j in range(k):
        l2=dot(L,L);D=1-l2
        if B.bounds()[1]>=0 or D.bounds()[0]<=0:raise Unknown('event admission')
        s=D.sqrt();d=add(scale(d,2*l2-1),scale(cross(d,L),2*s))
        if j+1<k:
            nextcenter=[-center[0],0,0];shift=sub(center,nextcenter)
            L=add(L,cross(shift,d));B=s+dot(shift,d);center=nextcenter
    b=cross(d,add(L,cross(center,d)));den=1+sgn*d[0]
    if den.bounds()[0]<=0:raise Unknown('chart pole')
    return [b[j]-sgn*b[0]*d[j]/den for j in (1,2)]+[d[j]/den for j in (1,2)]
