"""Exploratory projective incidence and chart differential helpers. Standard Bloch convention."""
import numpy as np
import math

def chart(d,K=None):
    x,y,z=d.T; north=z>=0; den=1+np.abs(z)
    a=np.where(north,1,(x-1j*y)/den); b=np.where(north,(x+1j*y)/den,1)
    if K is None:return a,b,None,None
    dx,dy,dz=K[:,0],K[:,1],K[:,2]
    da=np.where(north[:,None],0,(dx-1j*dy+a[:,None]*dz)/den[:,None]); db=np.where(north[:,None],(dx+1j*dy-b[:,None]*dz)/den[:,None],0)
    return a,b,da,db

def bloch(a,b):
    N=abs(a)**2+abs(b)**2; ab=a.conj()*b
    return np.stack((2*ab.real,2*ab.imag,abs(a)**2-abs(b)**2),axis=-1)/N[...,None]

def discr(q,rad,a,b,Q=None,da=None,db=None):
    # q: N x objects x 3, spinors: N; Q: N x 3 x derivatives (same for all objects).
    x,y,z=np.moveaxis(q,-1,0); a=a[:,None];b=b[:,None];N=abs(a)**2+abs(b)**2
    v=(x+1j*y)*a*a-2*z*a*b-(x-1j*y)*b*b
    D=rad**2-abs(v)**2/N**2
    if Q is None:return D,None
    dx,dy,dz=(Q[:,i,None,:] for i in range(3));a=a[...,None];b=b[...,None];da=da[:,None,:];db=db[:,None,:];x=x[...,None];y=y[...,None];z=z[...,None]
    dv=(dx+1j*dy)*a*a+2*(x+1j*y)*a*da-2*dz*a*b-2*z*(da*b+a*db)-(dx-1j*dy)*b*b-2*(x-1j*y)*b*db
    dn=2*np.real(a.conj()*da+b.conj()*db);N=N[...,None];v=v[...,None]
    dD=-2*np.real(v.conj()*dv)/N**2+2*abs(v)**2*dn/N**3
    return D,dD

def reflect(a,b,n):
    x,y,z=n.T
    # (n.sigma) i sigma_y conj(psi)
    A=z*b.conj()-(x-1j*y)*a.conj();B=(x+1j*y)*b.conj()+z*a.conj()
    return bloch(A,B)

# Floating interval sign filter. Every basic binary64 operation is expanded by one ulp.
# Inputs are exact represented floats; nonfinite intermediates force exact fallback.
class I:
    def __init__(self,x,y=None):self.l=float(x);self.h=float(x if y is None else y)
    @staticmethod
    def out(l,h):
        if not math.isfinite(l) or not math.isfinite(h):raise OverflowError
        lo=math.nextafter(l,-math.inf);hi=math.nextafter(h,math.inf)
        if not math.isfinite(lo) or not math.isfinite(hi):raise OverflowError
        return I(lo,hi)
    def __add__(a,b):return I.out(a.l+b.l,a.h+b.h)
    def __neg__(a):return I(-a.h,-a.l)
    def __sub__(a,b):return a+-b
    def __mul__(a,b):
        p=[a.l*b.l,a.l*b.h,a.h*b.l,a.h*b.h];return I.out(min(p),max(p))
    def sq(a):
        p=[a.l*a.l,a.h*a.h];return I.out(0 if a.l<=0<=a.h else min(p),max(p))

def cm(a,b):return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def ca(a,b):return (a[0]+b[0],a[1]+b[1])
def cs(a,b):return (a[0]-b[0],a[1]-b[1])
def scale(a,b):return (a[0]*b,a[1]*b)

def filter_sign(a,b,q,r):
    try:
        a=(I(a.real),I(a.imag));b=(I(b.real),I(b.imag));x,y,z=map(I,q);r=I(r)
        N=a[0].sq()+a[1].sq()+b[0].sq()+b[1].sq()
        v=cs(cs(cm((x,y),cm(a,a)),scale(cm(a,b),z+z)),cm((x,-y),cm(b,b)))
        D=r.sq()*N.sq()-v[0].sq()-v[1].sq()
        return 1 if D.l>0 else -1 if D.h<0 else None
    except OverflowError:return None

def dyad(xs):
    pairs=[float(x).as_integer_ratio() for x in xs];den=max(d for _,d in pairs);return [n*(den//d) for n,d in pairs]

def exact_sign(a,b,q,r):
    ar,ai,br,bi=dyad([a.real,a.imag,b.real,b.imag]);x,y,z,R=dyad([*q,r]);A=(ar,ai);B=(br,bi);N=ar*ar+ai*ai+br*br+bi*bi
    v=cs(cs(cm((x,y),cm(A,A)),scale(cm(A,B),2*z)),cm((x,-y),cm(B,B)))
    D=R*R*N*N-v[0]*v[0]-v[1]*v[1];return (D>0)-(D<0)
