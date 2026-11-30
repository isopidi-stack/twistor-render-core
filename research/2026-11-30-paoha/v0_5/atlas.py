"""Local implicit-boundary atlas, exact dyadic outward intervals."""
from fractions import Fraction as F
import interval_upstream as iv
from interval_upstream import I,D
import json,time
iv.BITS=112
def synthetic(x,y):
    a=(x+F(1,2)).sq()+y.sq(); b=(x-F(5,8)).sq()+(y-F(1,8)).sq()
    return -(a-F(9,64))*(a-F(1,64))*(b-F(1,64))
def physical(y,z):
    rho=y.sq()+z.sq();s=(1-rho).sqrt();g=10*s-1;e=F(1,10);R=F(4,5)
    return R*R-(-2*s*e*z).sq()-(z*g).sq()-(y*g+e*(2*rho-1)).sq()
def pred(fn,b):return fn(I(b[0],b[1]),I(b[2],b[3]))
def grad(fn,b):return fn(D(I(b[0],b[1]),[1,0]),D(I(b[2],b[3]),[0,1])).g
def sign(i):return 1 if i.l>0 else -1 if i.h<0 else 0
def face(fn,b,axis,x):
    c=list(b);c[2*axis]=c[2*axis+1]=x;return pred(fn,c)
def clipped_root(fn,b,axis,sgn,steps=14):
    a,z=b[2*axis:2*axis+2];l,h=a,z
    for _ in range(steps):
        m=(l+h)/2;v=face(fn,b,axis,m)*sgn
        if v.h<0:l=m
        else:h=m
    lower=l;l,h=a,z
    for _ in range(steps):
        m=(l+h)/2;v=face(fn,b,axis,m)*sgn
        if v.l>0:h=m
        else:l=m
    return lower,h

def analyze(fn,domain,depth,panels=4):
    start=time.perf_counter();stack=[(domain,0)];nodes=0;inside=F(0);unk=F(0);chartlo=F(0);charthi=F(0);charts=[];failed=[];boundary=0
    while stack:
        b,k=stack.pop();nodes+=1;a,c,d,e=b;area=(c-a)*(e-d);q=sign(pred(fn,b))
        if q>0:inside+=area;continue
        if q<0:continue
        if k<depth:
            m=(a+c)/2;n=(d+e)/2;stack.extend(((x,y,z,w),k+1) for x,y in ((a,m),(m,c)) for z,w in ((d,n),(n,e)));continue
        unk+=area;boundary+=1;g=grad(fn,b);axes=[i for i in (0,1) if sign(g[i])]
        if not axes:failed.append(b);charthi+=area;continue
        axis=max(axes,key=lambda i:min(abs(g[i].l),abs(g[i].h)));sgn=sign(g[axis]);t=1-axis;a0,a1=b[2*axis:2*axis+2];t0,t1=b[2*t:2*t+2];w=a1-a0;dt=(t1-t0)/panels
        ext=None
        for mult in (1,2,4,8):
            bb=list(b);bb[2*axis]=a0-mult*w;bb[2*axis+1]=a1+mult*w
            if bb[2*axis]<domain[2*axis] or bb[2*axis+1]>domain[2*axis+1]:continue
            try:
                if sign(grad(fn,bb)[axis])==sgn and sign(face(fn,bb,axis,bb[2*axis]))==-sgn and sign(face(fn,bb,axis,bb[2*axis+1]))==sgn:ext=bb;break
            except iv.Unknown:pass
        lo=F(0);hi=F(0)
        for j in range(panels):
            slab=list(b);slab[2*t]=t0+j*dt;slab[2*t+1]=t0+(j+1)*dt;l,h=clipped_root(fn,slab,axis,sgn);assert a0<=l<=h<=a1
            if sgn>0:lo+=(a1-h)*dt;hi+=(a1-l)*dt
            else:lo+=(l-a0)*dt;hi+=(h-a0)*dt
        chartlo+=lo;charthi+=hi
        charts.append({'cell':list(map(str,b)),'axis':axis,'sign':sgn,'extension':None if ext is None else list(map(str,ext)),'area':list(map(str,(lo,hi)))})
    return {'depth':depth,'panels':panels,'nodes':nodes,'boundary_cells':boundary,'monotone_cells':len(charts),'full_graph_cells':sum(x['extension'] is not None for x in charts),'unresolved_cells':len(failed),'rectangle_bounds':list(map(str,(inside,inside+unk))),'atlas_bounds':list(map(str,(inside+chartlo,inside+charthi))),'rectangle_width':float(unk),'atlas_width':float(charthi-chartlo),'seconds':time.perf_counter()-start,'charts':charts,'failed':[list(map(str,b)) for b in failed]}
if __name__=='__main__':
    out={}
    for name,fn,dom in [('annulus_island',synthetic,(F(-1),F(1),F(-1),F(1))),('asymmetric_mirror',physical,(F(-1,2),F(1,2),F(-1,2),F(1,2)))]:
        out[name]=[]
        for depth in (5,7,8):
            r=analyze(fn,dom,depth);out[name].append(r);print(name,{k:v for k,v in r.items() if k not in ('charts','failed')},flush=True)
            with open('ATLAS_RESULTS.json','w') as f:json.dump(out,f,indent=2)
