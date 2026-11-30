"""Research only: finite-bundle moment bounds in a common oriented-line chart."""
import interval_upstream as U
from fractions import Fraction as F
from itertools import product
import time,json
U.BITS=112
I=U.I; S=1<<U.BITS

def mid(a):return F(a.l+a.h,2*S)
def mag(a):return F(max(abs(a.l),abs(a.h)),S)
def sym(x):return I(-x,x)
def coords(box,k,sgn):
    t=U.trace(box,cap=k)
    if len(t['events'])!=k:raise U.Unknown(t['status'])
    p,d,_=t['events'][-1]
    b=U.sub(p,U.scale(d,U.dot(p,d)))
    den=1+sgn*d[0]
    if den.v.l<=0:raise U.Unknown('chart pole')
    return [b[j]-sgn*b[0]*d[j]/den for j in (1,2)]+[d[j]/den for j in (1,2)]

def cell(box,k,sgn,origin):
    c=[(l+h)/2 for l,h in box]; h=[(b-a)/2 for a,b in box]
    f=coords(box,k,sgn); fc=coords([(x,x) for x in c],k,sgn)
    J=[[mid(g) for g in y.g] for y in fc]
    M=[[mag(g-I(j)) for g,j in zip(y.g,row)] for y,row in zip(f,J)]
    err=[sum(m*w/2 for m,w in zip(row,h)) for row in M]
    remstd=[F(I(sum(m*m*w*w/3 for m,w in zip(row,h))).sqrt().h,S) for row in M]
    C=[[sum(J[i][a]*J[j][a]*h[a]**2/3 for a in range(4)) for j in range(4)] for i in range(4)]
    sig=[F(I(C[i][i]).sqrt().h,S) for i in range(4)]
    mu=[v.v-I(o)+sym(e) for v,o,e in zip(fc,origin,err)]
    cv=[[I(C[i][j])+sym(sig[i]*remstd[j]+sig[j]*remstd[i]+remstd[i]*remstd[j]) for j in range(4)] for i in range(4)]
    return mu,cv,err,C

def integrate(box,k,sgn,n):
    t=time.perf_counter();center=[(a+b)/2 for a,b in box]
    try:origin=[mid(x.v) for x in coords([(x,x) for x in center],k,sgn)]
    except U.Unknown as e:return {'n':n,'resolved':0,'failed':{'center: '+str(e):1},'seconds':time.perf_counter()-t}
    cells=[];fails={}
    for idx in product(range(n),repeat=4):
        q=[(a+(b-a)*i/n,a+(b-a)*(i+1)/n) for (a,b),i in zip(box,idx)]
        try:cells.append(cell(q,k,sgn,origin))
        except U.Unknown as e:fails[str(e)]=fails.get(str(e),0)+1
    if fails:return {'n':n,'resolved':len(cells),'failed':fails,'seconds':time.perf_counter()-t}
    w=F(1,n**4)
    mu=[sum((c[0][i]*w for c in cells),I(0)) for i in range(4)]
    cv=[[sum(((c[1][i][j]+c[0][i]*c[0][j])*w for c in cells),I(0))-mu[i]*mu[j] for j in range(4)] for i in range(4)]
    if n==1:cv=cells[0][1]
    for i in range(4):cv[i][i]=I(max(0,cv[i][i].l),cv[i][i].h,True)
    return {'n':n,'resolved':len(cells),'failed':{},'seconds':time.perf_counter()-t,'mean':[a+I(o) for a,o in zip(mu,origin)],'cov':cv,'max_remainder':max(max(c[2]) for c in cells),'linear_cov':cells[0][3] if n==1 else None}

def pack(x):
    if isinstance(x,I):return {'endpoints':[x.l,x.h],'decimal':x.out()}
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {k:pack(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [pack(y) for y in x]
    return x

def configs():
    return [('axial_1',1,-1,[F(0)]*4,F(1,64)),('axial_3',3,-1,[F(0)]*4,F(1,4096)),('axial_5',5,-1,[F(0)]*4,F(1,262144)),('offset_1',1,-1,[F(1,8),F(1,16),F(1,64),-F(1,128)],F(1,128)),('grazing_1',1,1,[1-F(1,1024),F(0),F(0),F(0)],F(1,65536)),('mixed_grazing',1,1,[F(1),F(0),F(0),F(0)],F(1,1024))]

if __name__=='__main__':
    out={}
    for name,k,sgn,c,h in configs():
        box=[(x-h,x+h) for x in c];out[name]={'k':k,'sgn':sgn,'box':box,'runs':[]}
        for n in ([1,2,4] if name!='mixed_grazing' else [1,2]):
            r=integrate(box,k,sgn,n);out[name]['runs'].append(r)
            print(name,n,r['resolved'],r['failed'],r['seconds'],float(max((x.width() for row in r.get('cov',[]) for x in row),default=F(0))),flush=True)
        with open('RESULTS.json','w') as f:json.dump({'bits':U.BITS,'cases':pack(out)},f,indent=2)
