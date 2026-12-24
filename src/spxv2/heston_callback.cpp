// Per-contract low-level scalar callback. OpenAI Codex assisted.
// Layout S,K,T,r,q,v0,kappa,theta,xi,rho,measure.
#include <cmath>
#include <complex>
#include <limits>
using Z=std::complex<double>;

static Z log_plus(Z x){
    if(std::abs(x)>.001) return std::log(1.0+x);
    Z value=x, power=x;
    for(int i=2;i<=7;i++){power*=-x;value+=power/double(i);}
    return value;
}

extern "C" double integrand06(double u,void* data){
    const double *p=static_cast<const double*>(data);
    const double S=p[0],K=p[1],T=p[2],r=p[3],q=p[4],v=p[5],k=p[6],th=p[7],x=p[8],rho=p[9],j=p[10];
    const double a=std::log(S/K)+(r-q)*T,b=k-j*rho*x;
    if(u==0){
        const double bt=b*T;
        double h=std::abs(bt)<1.e-5 ? T*(1-bt/2+bt*bt/6-bt*bt*bt/24) : -std::expm1(-bt)/b;
        double integral=std::abs(bt)<1.e-5 ?
            T*T*(.5-bt/6+bt*bt/24-bt*bt*bt/120) : (T-h)/b;
        return a+(j-.5)*(v*h+k*th*integral);
    }
    Z y(0,u),A=u*u+(1-2*j)*y,B=b-rho*x*y;
    Z d=std::sqrt(B*B+x*x*A);
    if (d.real()<0) d=-d;
    Z H=std::abs(d*T)<1.e-5 ? T*.5*(1.-d*T/2.+d*d*T*T/6.-d*d*d*T*T*T/24.) :
                              (1.-std::exp(-d*T))/(2.*d);
    Z minus=B.real()>=0 ? -x*x*A/(B+d) : B-d;
    Z R=1.+minus*H;
    Z D=-A*H/R,C=k*th*((minus/(x*x))*T-2.*log_plus(minus*H)/(x*x));
    return std::exp(y*a+C+D*v).imag()/u;
}
