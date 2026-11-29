#include "camera_reference.hpp"
#include <random>
// Exact round-to-nearest-even of an integer times 2^e, without division.
static double round_dyadic(cpp_int n,int e){
 U sign=0;if(n<0){sign=U(1)<<63;n=-n;}if(!n)return 0.;
 int h=int(boost::multiprecision::msb(n)), E=h+e;
 if(E>1023)return std::bit_cast<double>(sign|U(0x7ff0000000000000));
 int shift=E>=-1022?h-52:-1074-e;
 cpp_int q;
 if(shift<=0)q=n<<(-shift);else{q=n>>shift;cpp_int r=n-(q<<shift),half=cpp_int(1)<<(shift-1);if(r>half||(r==half&&bool(q&1)))++q;}
 U m=q.convert_to<U>();if(E<-1022)return std::bit_cast<double>(sign|m);
 if(m==(U(1)<<53)){m>>=1;++E;}if(E>1023)return std::bit_cast<double>(sign|U(0x7ff0000000000000));
 return std::bit_cast<double>(sign|(U(E+1023)<<52)|(m&((U(1)<<52)-1)));
}
struct Cache{
 ExactDelta d; int p=0, refinements=0;cpp_int alo,ahi,clo,chi;double c=0;bool imag_ready=false;
 explicit Cache(const ExactDelta& v):d(v){if(d.i<=0)throw std::domain_error("restricted positive imaginary discriminant");refine(128);}
 void refine(int bits){p=bits;++refinements;auto h=bounds(d.r*d.r+d.i*d.i,2*d.e,p);int e=std::min(-p,d.e);cpp_int R=d.r<<(d.e-e),H0=h.lo<<(-p-e),H1=h.hi<<(-p-e);cpp_int ra=H0+R,rb=H0-R;if(ra<0)ra=0;if(rb<0)rb=0;auto a0=bounds(ra,e-1,p),a1=bounds(H1+R,e-1,p),b0=bounds(rb,e-1,p),b1=bounds(H1-R,e-1,p);alo=-a1.hi;ahi=-a0.lo;clo=-b1.hi;chi=-b0.lo;double l=round_dyadic(clo,-p),u=round_dyadic(chi,-p);imag_ready=std::bit_cast<U>(l)==std::bit_cast<U>(u);c=l;}
 Affine observe(double s){auto S=decode(s);for(;;){int e=std::min(-p,S.e);cpp_int ss=align(S,e);double a=round_dyadic(ss+(alo<<(-p-e)),e),b=round_dyadic(ss+(ahi<<(-p-e)),e);if(imag_ready&&std::bit_cast<U>(a)==std::bit_cast<U>(b))return {a,c,p};if(p>=2048)return {};refine(p*2);}}
};
static U word(double a){return std::bit_cast<U>(a);}
static bool same(Affine a,Affine b){return a.bits&&b.bits&&word(a.a)==word(b.a)&&word(a.c)==word(b.c);}
struct Ray{Input in;ExactDelta d;std::vector<double> s;std::vector<Affine> expected;};
int main(int argc,char**argv){if(argc!=2)return 2;std::string dir=argv[1];std::ofstream out(dir+"/validation.csv"),tim(dir+"/timings.csv"),round(dir+"/rounding.csv");if(!out||!tim||!round)return 3;
 out<<"region,ray,sample,x,y,z,s,ref_a,ref_c,baseline_a,baseline_c,cached_a,cached_c,baseline_bits,cached_bits,pass\n"<<std::setprecision(17);
 round<<"test,n,e,expected_bits,observed_bits,pass\n";std::mt19937_64 rng(172903);size_t rndpass=0,rndtotal=0;
 auto check=[&](std::string label,cpp_int n,int e){double a=round_dyadic(n,e),b=e>=0?quotient(n<<e,cpp_int(1)):quotient(n,cpp_int(1)<<(-e));bool ok=word(a)==word(b);rndpass+=ok;++rndtotal;round<<label<<','<<n<<','<<e<<','<<std::hex<<word(b)<<','<<word(a)<<std::dec<<','<<ok<<'\n';};
 for(int j=0;j<12000;++j){cpp_int n=0;int limbs=1+rng()%20;for(int k=0;k<limbs;++k){n<<=64;n+=rng();}if(j&1)n=-n;check("random",n,int(rng()%3300)-2600);}
 for(int e:{-2200,-1076,-1075,-1074,-1073,-1023,-54,-53,-52,0,970,971,972,1023})for(int i=-4;i<=4;++i)for(int s:{-1,1}){check("boundary",s*((cpp_int(1)<<53)+i),e);check("tiny",cpp_int(s*i),e);}
 std::cerr<<"rounding "<<rndpass<<'/'<<rndtotal<<'\n';
 std::array<std::vector<Ray>,2> regions;size_t total=0,passed=0;const int RAYS=128,N=512;
 for(int view=0;view<2;++view){size_t pp=0;int levels[5]={};int refs=0;for(int r=0;r<RAYS;++r){int i=(r*73+17)%256,j=(r*119+31)%256;double x,y,z;if(!view){x=3.*(i+.5)/256-1.5;y=3.*(j+.5)/256-1.5;z=std::ldexp(1.,-20);}else{double t=1.+std::ldexp(double(i)-127.5,-47);x=.6*t;y=.8*t;z=std::ldexp(1.+double(j)/256,-80);}Input in{"persistent",x,y,z,1.,-1};Ray ray{in,delta1(in),{}, {}};
 HP X=x,Y=y,Z=z,R=X*X+Y*Y+Z*Z-1,I=2*Z,H=sqrt(R*R+I*I);HP a,c;if(R>=0){a=-sqrt((H+R)/2);c=I/(2*a);}else{c=-sqrt((H-R)/2);a=I/(2*c);}double center=static_cast<double>(-a);double s=center;for(int q=0;q<N/2;++q)s=std::nextafter(s,0.);Cache cache(ray.d);
 for(int k=0;k<N;++k){if(!view)s=std::ldexp(double(k),-8);else if(k)s=std::nextafter(s,std::numeric_limits<double>::infinity());ray.s.push_back(s);Affine ref{static_cast<double>(a+HP(s)),static_cast<double>(c),1};ray.expected.push_back(ref);auto base=affine(ray.d,s),v=cache.observe(s);bool ok=same(base,ref)&&same(v,ref);++total;passed+=ok;pp+=ok;int l=0;for(int b=128;b<v.bits;b*=2)++l;if(v.bits&&l<5)++levels[l];out<<view<<','<<r<<','<<k<<','<<x<<','<<y<<','<<z<<','<<s<<','<<ref.a<<','<<ref.c<<','<<base.a<<','<<base.c<<','<<v.a<<','<<v.c<<','<<base.bits<<','<<v.bits<<','<<ok<<'\n';}
 refs+=cache.refinements;regions[view].push_back(std::move(ray));}std::cerr<<"region "<<view<<" matches "<<pp<<'/'<<RAYS*N<<" refinements "<<refs<<" levels ";for(auto l:levels)std::cerr<<l<<' ';std::cerr<<'\n';}
 tim<<"region,trial,method,calls,ns_per_observation,init_ns_per_ray,refinements,ok\n"<<std::setprecision(12);
 for(int view=0;view<2;++view)for(int trial=0;trial<3;++trial)for(int order=0;order<3;++order){int method=(order+trial)%3;auto& rays=regions[view];int repeat=method==0?1:4;size_t calls=0,ok=0,refinements=0;double init_ns=0,read_ns=0;auto start=std::chrono::steady_clock::now();for(auto& ray:rays){if(method==0){for(int k=0;k<N;++k){auto v=affine(ray.d,ray.s[k]);ok+=same(v,ray.expected[k]);++calls;}}else{auto t0=std::chrono::steady_clock::now();Cache cache(ray.d);if(method==2){for(double s:ray.s)cache.observe(s);}auto t1=std::chrono::steady_clock::now();init_ns+=std::chrono::duration<double,std::nano>(t1-t0).count();for(int rep=0;rep<repeat;++rep)for(int k=0;k<N;++k){auto v=cache.observe(ray.s[k]);ok+=same(v,ray.expected[k]);++calls;}auto t2=std::chrono::steady_clock::now();read_ns+=std::chrono::duration<double,std::nano>(t2-t1).count();refinements+=cache.refinements;}}
 auto end=std::chrono::steady_clock::now();double ns=std::chrono::duration<double,std::nano>(end-start).count();tim<<view<<','<<trial<<','<<method<<','<<calls<<','<<(method==2?read_ns:ns)/calls<<','<<init_ns/RAYS<<','<<refinements<<','<<ok<<'\n';if(ok!=calls)return 5;}
 return passed==total&&rndpass==rndtotal?0:1;
}
