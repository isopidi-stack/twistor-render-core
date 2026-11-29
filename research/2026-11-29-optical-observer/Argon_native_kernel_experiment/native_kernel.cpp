// Isolated research only. No Argon project code or production entrypoints.
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
using boost::multiprecision::cpp_int;
using U=std::uint64_t; using C=std::complex<double>;
struct Input{std::string group; double x,y,z,b; int sheet;};
struct Result{bool ok=false, fallback=false; C d{},w{}; std::array<double,3> k{};};
struct Dyadic{cpp_int n; int e;};
static Dyadic decode(double x){U u=std::bit_cast<U>(x), f=u&((U(1)<<52)-1); int E=int((u>>52)&2047); if(E==2047)throw std::domain_error("nonfinite");cpp_int n=E?(f|(U(1)<<52)):f;if(u>>63)n=-n;return {n,E?E-1075:-1074};}
// Exact quotient rounded nearest, ties to even, including subnormal and overflow.
static double quotient(cpp_int n,const cpp_int& d){if(d<=0)throw std::domain_error("denominator");U sign=0;if(n<0){sign=U(1)<<63;n=-n;}if(!n)return 0.;int e=int(boost::multiprecision::msb(n))-int(boost::multiprecision::msb(d));if(e>=0){if(n<(d<<e))--e;}else if((n<<(-e))<d)--e;if(e>1023)return std::bit_cast<double>(sign|U(0x7ff0000000000000));int shift=e>=-1022?52-e:1074;cpp_int a=n,b=d;if(shift>=0)a<<=shift;else b<<=-shift;cpp_int q=a/b,r=a%b; if(2*r>b||(2*r==b&&bool(q&1)))++q;U m=q.convert_to<U>();if(e<-1022)return std::bit_cast<double>(sign|m);if(m==(U(1)<<53)){m>>=1;++e;}if(e>1023)return std::bit_cast<double>(sign|U(0x7ff0000000000000));return std::bit_cast<double>(sign|(U(e+1023)<<52)|(m&((U(1)<<52)-1)));}
static C exact_delta(const Input& p){std::array<Dyadic,4> a{decode(p.x),decode(p.y),decode(p.z),decode(p.b)};int e=1024;for(auto& v:a)if(v.n!=0)e=std::min(e,v.e);if(a[3].n==0)throw std::domain_error("b zero");std::array<cpp_int,4> t;for(int j=0;j<4;++j){if(a[j].n!=0)t[j]=a[j].n<<(a[j].e-e);}auto& [x,y,z,b]=t;cpp_int den=b*b,r=x*x+y*y+z*z-den,i=2*b*z;return {quotient(r,den),quotient(i,den)};}
static Result eval(const Input& p,int method){Result out; if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z)||!std::isfinite(p.b)||p.b==0||std::abs(p.sheet)!=1)return out;double l=method==0?1.:std::abs(p.b),x=p.x/l,y=p.y/l,z=p.z/l,b=p.b/l; if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(z))return out;double r=x*x+y*y+z*z-b*b,i=z==0?0.:2*b*z; double M=x*x+y*y+z*z+b*b;out.d={r,i};if(method==2||(method==3&&(!std::isfinite(M)||!std::isfinite(r)||!std::isfinite(i)||std::max(std::abs(r),std::abs(i))<0.05*M||std::abs(r)<1e-14*M||(p.z!=0&&(!std::isnormal(z)||!std::isnormal(i)))))){out.fallback=method==3;out.d=exact_delta(p);}if(!std::isfinite(out.d.real())||!std::isfinite(out.d.imag())||out.d==C{})return out;C w=double(p.sheet)*std::sqrt(out.d);double a=w.real(),c=w.imag(),den=a*a+b*b;out.k={(a*x+b*y)/den,(a*y-b*x)/den,c/b};out.w=w*l;out.ok=std::isfinite(den)&&den>0&&out.w!=C{}&&std::isfinite(out.w.real())&&std::isfinite(out.w.imag());for(double v:out.k)out.ok=out.ok&&std::isfinite(v);return out;}
static volatile double sink=0;
int main(int argc,char** argv){if(argc!=4)return 2;std::ifstream in(argv[1]);std::ofstream out(argv[2]),times(argv[3]);if(!in||!out||!times)return 3;std::vector<Input> data;std::string g;U x,y,z,b;int s;while(in>>g>>std::hex>>x>>y>>z>>b>>std::dec>>s)data.push_back({g,std::bit_cast<double>(x),std::bit_cast<double>(y),std::bit_cast<double>(z),std::bit_cast<double>(b),s});if(data.empty()||!in.eof())return 4;out<<"index,method,ok,fallback,dr,di,wr,wi,kx,ky,kz\n"; for(size_t j=0;j<data.size();++j)for(int m=0;m<4;++m){auto v=eval(data[j],m);out<<j<<','<<m<<','<<v.ok<<','<<v.fallback;for(double w:{v.d.real(),v.d.imag(),v.w.real(),v.w.imag(),v.k[0],v.k[1],v.k[2]})out<<','<<std::hex<<std::setw(16)<<std::setfill('0')<<std::bit_cast<U>(w)<<std::dec;out<<'\n';}
// Same input array and loop, rotated method order. No file IO in timed region.
 times<<"group,trial,method,calls,ns_per_call,ok_count,fallback_count\n";for(std::string group:{"mixed","random","off_axis"}){std::vector<Input> v;for(auto& p:data)if((group=="mixed"&&p.group!="boundary")||p.group==group)v.push_back(p);int repeat=std::max(1,int(200000/v.size()));for(int m=0;m<4;++m)for(auto& p:v){auto r=eval(p,m);sink=r.k[0];}for(int t=0;t<5;++t)for(int j=0;j<4;++j){int m=(j+t)%4;size_t ok=0,fb=0;double acc=0;auto start=std::chrono::steady_clock::now();for(int k=0;k<repeat;++k)for(auto& p:v){auto r=eval(p,m);ok+=r.ok;fb+=r.fallback;if(r.ok)acc+=r.k[0];}auto end=std::chrono::steady_clock::now();sink=acc;auto calls=v.size()*repeat;double ns=std::chrono::duration<double,std::nano>(end-start).count()/calls;times<<group<<','<<t<<','<<m<<','<<calls<<','<<std::setprecision(12)<<ns<<','<<ok<<','<<fb<<'\n';}}}
