// European reference and volatility inversion. OpenAI Codex assisted.
// The solver follows Brent's bracketed interpolation and bisection method.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace {
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
constexpr double sqrt_two = 1.41421356237309504880;
constexpr double normalizer = 0.39894228040143267794;
enum State { SUCCESS, INVALID, NO_CARRY, EXPIRED, BELOW, ABOVE, BOUNDARY,
             NO_BRACKET, FLAT_VEGA, NO_CONVERGENCE, REPRICE_ERROR };
double Phi(double x) {return 0.5 * std::erfc(-x/sqrt_two);}

struct European {
    double spot,forward,strike,discount,years,sign;
    bool valid() const {
        return spot>0 && forward>0 && strike>0 && discount>0 && years>=0 &&
               std::isfinite(spot) && std::isfinite(forward) && std::isfinite(strike) &&
               std::isfinite(discount) && std::isfinite(years) && std::abs(sign)==1;
    }
    double intrinsic() const {return discount*std::max(sign*(forward-strike),0.0);}
    double premium(double sigma, double* delta=nullptr, double* vega=nullptr) const {
        const double v=sigma*std::sqrt(years);
        if (v==0) {
            const double hit=sign*(forward-strike);
            if (delta) *delta=sign*discount*forward/spot*(hit>0 ? 1.0 : hit==0 ? 0.5 : 0.0);
            if (vega) *vega=forward==strike ? discount*forward*std::sqrt(years)*normalizer : 0;
            return intrinsic();
        }
        const double d1=std::log(forward/strike)/v+v/2;
        const double d2=d1-v;
        if (delta) *delta=sign*discount*forward/spot*Phi(sign*d1);
        if (vega) *vega=discount*forward*std::sqrt(years)*normalizer*std::exp(-0.5*d1*d1);
        // Compute the cheaper wing directly. Add parity intrinsic for the other side.
        const double otm=(forward<=strike) ?
            forward*Phi(d1)-strike*Phi(d2) :
            strike*Phi(-d2)-forward*Phi(-d1);
        return intrinsic()+discount*otm;
    }
};

int recover(const European& q, double observed,double& vol,double& value,
            double& delta,double& vega,double& iterations,double& endpoint) {
    if (!std::isfinite(q.forward) || !std::isfinite(q.discount)) return NO_CARRY;
    if (!q.valid() || !std::isfinite(observed)) return INVALID;
    if (q.years==0) return EXPIRED;
    const double lower=q.intrinsic();
    const double upper=q.discount*(q.sign>0 ? q.forward : q.strike);
    if (observed<lower) return BELOW;
    if (observed>upper) return ABOVE;
    if (observed==lower || observed==upper) return BOUNDARY;
    double a=1e-8, b=1, fa=q.premium(a)-observed, fb=q.premium(b)-observed;
    while(fb<0 && b<8) {
        b*=2;
        fb=q.premium(b)-observed;
    }
    endpoint=b;
    if(!std::isfinite(fa)||!std::isfinite(fb)||fa>0||fb<0) return NO_BRACKET;
    if (fa==0 && fb==0) return FLAT_VEGA;
    if (fa==0) {b=a;fb=fa;}
    if (std::abs(fa)<std::abs(fb)) {std::swap(a,b);std::swap(fa,fb);}
    double c=a, fc=fa, prior=c;
    bool bisected=true;
    int steps=0;
    while(fb!=0 && std::abs(b-a)>2e-13 && steps<100) {
        ++steps;
        double proposal;
        if (fa!=fc && fb!=fc) {
            proposal=a*fb*fc/((fa-fb)*(fa-fc)) + b*fa*fc/((fb-fa)*(fb-fc)) +
                     c*fa*fb/((fc-fa)*(fc-fb));
        } else {
            proposal=b-fb*(b-a)/(fb-fa);
        }
        const double safe=(3*a+b)/4;
        const double last=bisected ? std::abs(b-c) : std::abs(c-prior);
        if (!std::isfinite(proposal) || proposal<=std::min(safe,b) || proposal>=std::max(safe,b)
            || std::abs(proposal-b)>=last/2 || last<2e-13) {
            proposal=(a+b)/2;
            bisected=true;
        } else {
            bisected=false;
        }
        const double value_at_trial=q.premium(proposal)-observed;
        if (!std::isfinite(value_at_trial)) return NO_CONVERGENCE;
        prior=c;
        c=b;
        fc=fb;
        if ((fa<0 && value_at_trial>0) || (fa>0 && value_at_trial<0) || value_at_trial==0) {
            b=proposal;
            fb=value_at_trial;
        } else {
            a=proposal;
            fa=value_at_trial;
        }
        if (std::abs(fa)<std::abs(fb)) {std::swap(a,b);std::swap(fa,fb);}
    }
    iterations=steps;
    if (steps>=100 && fb!=0 && std::abs(b-a)>2e-13) return NO_CONVERGENCE;
    value=q.premium(b,&delta,&vega);
    if (!std::isfinite(value)||!std::isfinite(delta)||!std::isfinite(vega)||std::abs(value-observed)>1e-7)
        return REPRICE_ERROR;
    if (vega<=1e-8) return FLAT_VEGA;
    vol=b;
    return SUCCESS;
}
}

extern "C" void bs_batch(std::size_t count,const double *rows,double *output) {
    for (std::size_t j=0;j<count;++j) {
        const double *x=rows+8*j;
        double *y=output+7*j;
        std::fill(y,y+7,NaN);
        European option{x[0],x[1],x[2],x[3],x[4],x[5]};
        if (!std::isnan(x[7])) {
            if (!option.valid() || !std::isfinite(x[7]) || x[7]<0) {y[0]=INVALID;continue;}
            y[2]=option.premium(x[7],y+3,y+4);
            y[0]=std::isfinite(y[2]) && std::isfinite(y[3]) && std::isfinite(y[4]) ? SUCCESS : INVALID;
        } else {
            y[0]=recover(option,x[6],y[1],y[2],y[3],y[4],y[5],y[6]);
        }
    }
}
