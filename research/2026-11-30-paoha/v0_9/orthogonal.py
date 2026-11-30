"""Exact bounded Fourier coefficients for exp(a cos(pi x)); orthogonal residual observer."""
from spectral import F,I,ends,record,inter
from validate import decode,residual,contains
from math import factorial
from pathlib import Path
import json,mpmath as mp

def bessel(n,a,N=24):
    # I_n(a) = sum_{k>=0}(a/2)^(2k+n)/(k!(k+n)!). Nonnegative terms.
    z=a/2;total=sum((z**(2*k+n)/ (factorial(k)*factorial(k+n)) for k in range(N)),F(0))
    first=z**(2*N+n)/(factorial(N)*factorial(N+n));ratio=z*z/((N+1)*(N+n+1));assert 0<=ratio<1
    return I(total,total+first/(1-ratio))
def main():
    data=json.loads(Path('RESULTS.json').read_text());val=json.loads(Path('VALIDATION.json').read_text());a=F(1,4);K=4
    A=[bessel(n,a)*(1 if n==0 else 2) for n in range(K+1)]
    energy=(sum((v.sq()*(1 if i==0 else F(1,2)) for i,v in enumerate(A)),I(0))).sq()
    full=bessel(0,2*a).sq();res=inter(full-energy,I(0,4)).sqrt()
    rows=[]
    for run in data['runs']:
        mom={tuple(map(int,k.split(','))):decode(v) for k,v in run['moments'].items()};fres=residual(mom)
        proj=sum((A[i]*A[j]*v for (i,j),v in mom.items()),I(0));err=ends(fres*res)[1]
        out=proj+I(-err,err);ref=mp.mpf(val['new_observations'][str(run['panels'])]['analytic_sensor_reference']);assert contains(out,ref)
        rows.append({'panels':run['panels'],'sensor':record(out),'spectral_tail_bound':str(err),'indicator_residual':record(fres),'previous_sensor_width':val['new_observations'][str(run['panels'])]['analytic_sensor']['width']})
    for i,v in enumerate(A):assert contains(v,mp.besseli(i,mp.mpf('.25'))*(1 if i==0 else 2))
    out={'basis':'cos(m*pi*x)cos(n*pi*t)','sensor_coefficients_1d':[record(v) for v in A],'sensor_L2_residual':record(res),'runs':rows,'checks':len(rows)+len(A)}
    Path('ORTHOGONAL_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
