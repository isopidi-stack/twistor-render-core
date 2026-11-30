"""Bound mixed implicit derivatives on boundary panels; reuse original exact root brackets."""
from domains import *
from pathlib import Path
class H:
    __slots__=('v','g','h')
    def __init__(self,v,g=None,h=None):
        self.v=I(v);self.g=tuple(I(x) for x in (g if g is not None else [0]*4));self.h=tuple(tuple(I(x) for x in row) for row in (h if h is not None else [[0]*4]*4))
    def co(self,b):return b if isinstance(b,H) else H(b)
    def __add__(a,b):
        b=a.co(b);return H(a.v+b.v,[x+y for x,y in zip(a.g,b.g)],[[a.h[i][j]+b.h[i][j] for j in range(4)] for i in range(4)])
    __radd__=__add__
    def __neg__(a):return H(-a.v,[-x for x in a.g],[[-x for x in row] for row in a.h])
    def __sub__(a,b):return a+-a.co(b)
    def __rsub__(a,b):return a.co(b)+-a
    def __mul__(a,b):
        b=a.co(b);return H(a.v*b.v,[x*b.v+a.v*y for x,y in zip(a.g,b.g)],[[a.h[i][j]*b.v+a.v*b.h[i][j]+a.g[i]*b.g[j]+b.g[i]*a.g[j] for j in range(4)] for i in range(4)])
    __rmul__=__mul__
    def sq(a):return H(a.v.sq(),[2*a.v*x for x in a.g],[[2*(a.g[i]*a.g[j]+a.v*a.h[i][j]) for j in range(4)] for i in range(4)])
    def sqrt(a):
        if a.v.l<=0:raise iv.Unknown('nontransverse')
        v=a.v.sqrt();p=I(1)/(2*v);q=-I(1)/(4*v.sq()*v)
        return H(v,[p*x for x in a.g],[[p*a.h[i][j]+q*a.g[i]*a.g[j] for j in range(4)] for i in range(4)])
def decode(b):return I(F(b[0]),F(b[1]))
def intersect(a,b):
    l,h=max(a.l,b.l),min(a.h,b.h);assert l<=h;return I(l,h,True)
def refine(run,e=F(1,10),R=F(4,5)):
    start=time.perf_counter();n=run['panels']//4;dt=F(2,n);total=[I(0),I(0)];rows=[];tightened=0
    for row in run['rows']:
        w,j=row[:2];a=-1+dt*j;b=a+dt;m=(a+b)/2;r=decode(row[5]);t=I(a,b)
        q=val(w,*[H(v,[int(i==j) for j in range(4)]) for i,v in enumerate((r,t,I(e),I(R)))])
        g,h=q.g,q.h;assert g[0].h<0
        rt=-g[1]/g[0];center=bracket(w,I(m),I(e),I(R),48);cg=gradient(w,center,I(m),I(e),I(R)).g
        out=[]
        for j in (2,3):
            rp=-g[j]/g[0];rpt=-(h[j][1]+h[j][0]*rt+h[0][1]*rp+h[0][0]*rp*rt)/g[0]
            slope=rt*rp+r*rpt
            err=slope.width()*dt*dt/8
            approx=center*(-cg[j]/cg[0])*I(dt)+I(-err,err)
            old=decode(row[j+1]);new=intersect(approx,old);tightened+=new.width()<old.width();out.append(new);total[j-2]+=new
        rows.append([w,row[1],*[list(map(str,ends(x))) for x in out]])
    return {'panels':4*n,'seconds':time.perf_counter()-start,'bounds':[list(map(str,ends(x))) for x in total],'display':[x.out() for x in total],'widths':[float(x.width()) for x in total],'tightened_integrands':tightened,'rows':rows}
if __name__=='__main__':
    data=json.loads(Path('RESULTS.json').read_text());runs=[]
    for run in data['runs']:
        q=refine(run);runs.append(q);print({k:v for k,v in q.items() if k!='rows'},flush=True)
    Path('SECOND_ORDER.json').write_text(json.dumps(runs,indent=2))
