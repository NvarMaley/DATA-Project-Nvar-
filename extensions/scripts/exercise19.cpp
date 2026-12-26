// Projected implicit Euler on a log-spot grid. OpenAI Codex assisted.
#include <cmath>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace {
constexpr int M=400;
// For each dividend, time is the last eligible close as days since valuation.
// Immediate exercise is withheld until the next close for the continuation mark.
double solve(int n,double s,double k,double vol,double rate,int side,int days,int next,
             const double* events,int count,bool american){
    const int mid=n/2;
    double width=std::max({.25,6*vol*std::sqrt(days/365.),std::abs(std::log(k/s))+.15});
    const double h=width/(mid-1), dx=std::exp(h);
    double stock[M],pay[M],value[M],temp[M],inv[M],coeff[M];
    stock[mid]=s;
    for(int i=mid+1;i<n;i++)stock[i]=stock[i-1]*dx;
    for(int i=mid-1;i>=0;i--)stock[i]=stock[i+1]/dx;
    for(int i=0;i<n;i++) value[i]=pay[i]=std::max(0.,side*(stock[i]-k));
    double lower=.5*vol*vol/(h*h), upper=lower;
    const double drift=(rate-.5*vol*vol)/h;
    if(std::abs(drift)<=2*lower){lower-=.5*drift; upper+=.5*drift;}
    else {lower+=std::max(0.,-drift); upper+=std::max(0.,drift);}
    std::vector<int> boundaries{0,next,days};
    for(int j=0;j<count;j++)boundaries.push_back(int(events[2*j]));
    std::sort(boundaries.begin(),boundaries.end());
    boundaries.erase(std::unique(boundaries.begin(),boundaries.end()),boundaries.end());
    int remain=n;
    for(int l=int(boundaries.size())-1;l>0;l--){
        int from=boundaries[l],to=boundaries[l-1];
        int steps=std::clamp(int(std::round(remain*double(from-to)/from)),1,remain-l+1);
        remain-=steps;
        double dt=double(from-to)/365/steps;
        double a=dt*lower,b=1+dt*(lower+upper+rate),c=dt*upper;
        coeff[0]=0;
        for(int i=1;i<n-1;i++){
            inv[i]=1/(b-a*coeff[i-1]);
            coeff[i]=c*inv[i];
        }
        for(int j=0;j<steps;j++){
            // Linear far-field extrapolation: affine in spot, discounted intercept.
            const double left=value[0]+(value[0]-value[1])/(dx-1);
            const double right=value[n-1]-(value[n-1]-value[n-2])*dx/(dx-1);
            const double disc=rate*dt/(1+rate*dt);
            value[0]-=disc*left;
            value[n-1]-=disc*right;
            for(int i=1;i<n-1;i++)value[i]=(value[i]+a*value[i-1])*inv[i];
            for(int i=n-2;i>0;i--)value[i]+=coeff[i]*value[i+1];
            if(american && to>=next)
                for(int i=0;i<n;i++) value[i]=std::max(pay[i],value[i]);
        }
        for(int j=count-1;j>=0;j--)if(events[2*j]==to){
            double cash=events[2*j+1];
            int m=0;
            for(int i=0;i<n;i++){
                double q=std::max(0.,stock[i]-cash);
                while(m<n-2 && stock[m+1]<q)++m;
                double price=value[m]+(value[m+1]-value[m])*(q-stock[m])/(stock[m+1]-stock[m]);
                if(q<stock[0]){
                    double bond=k*std::exp(-rate*(days-to)/365.);
                    double at_zero=side==1?0.:(american?std::max(k,bond):bond);
                    price=at_zero+(value[0]-at_zero)*q/stock[0];
                }
                temp[i]=std::max((american && to>=next)?pay[i]:0.,price);
            }
            std::copy(temp,temp+n,value);
        }
    }
    return value[mid];
}
}
// Columns S K sigma r side days next count then pairs (last eligible close, cash).
extern "C" int solve_batch(int rows,int stride,const double* x, double* out){
    for(int i=0;i<rows;i++,x+=stride,out+=4){
        int ne=int(x[7]);
        if(!(x[0]>0 && x[1]>0 && x[2]>0 && std::abs(x[4])==1 && x[5]>=x[6] && x[6]>0 &&
             ne>=0 && ne<=30 && 8+2*ne<=stride))return i+1;
        for(int j=0;j<ne;j++)if(x[8+2*j]<0 || x[8+2*j]>=x[5] || x[9+2*j]<0)return i+1;
        for(int j=0;j<4;j++){
            int n= j==0?100:j==1?200:400;
            out[j]=solve(n,x[0],x[1],x[2],x[3],int(x[4]),int(x[5]),int(x[6]),x+8,ne,j<3);
            if(!std::isfinite(out[j]))return i+1;
        }
    }
    return 0;
}
