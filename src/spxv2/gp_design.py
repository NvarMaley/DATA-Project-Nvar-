"""Notebook 12: pre-freeze exact GP design with no data readers or release logic.

OpenAI Codex assisted. Adapted only the price-surrogate algebra from the earlier
implementation worktree. Lecture 10, printed slides 60–62, motivates the
separate two-state illustration. No calibration-objective GP is reused.
"""
import json
import sys
from time import perf_counter, process_time

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri

from .stage import ROOT

SEED = json.loads((ROOT/'config/acceptance.json').read_text())['seeds']['extensions']
KERNELS = ('matern52', 'rbf')
MEANS = ('constant', 'analytic')
GROUPS = (256, 512, 1024)
LEVELS = (.50, .90, .95)
JITTER = (1e-10, 1e-8, 1e-6)
COLUMNS = ('price','price_sd','gradient','gradient_sd','direct','direct_sd','distance')
QUANTITIES = (('price',0,0), ('delta_gradient',2,1), ('delta_direct',4,1))


def physical(x):
    """S, K, T in years, r, q, v0, kappa, theta, xi, rho. All rates decimal."""
    x = np.asarray(x, dtype=float)
    if x.ndim!=2 or x.shape[1]!=10 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite physical matrix with ten columns')
    if (x[:,[0,1,2,5]]<=0).any() or (x[:,6:9]<0).any() or (abs(x[:,9])>1).any():
        raise ValueError('Out-of-domain option inputs')
    return x


def transform(x, grid=False):
    m = np.log(x[:,1]/x[:,0])
    if grid:
        return np.column_stack((m, np.sqrt(x[:,5])))
    return np.column_stack((m, x[:,2:]))


def reference(x, mean):
    # Constant empirical offsets for both residuals are learned on training data.
    if mean=='constant':
        return np.zeros((len(x),2))
    if mean!='analytic':
        raise ValueError(mean)
    s,k,t,r,q,v = x[:,:6].T
    vol = np.sqrt(v*t)
    h = (np.log(s/k)+(r-q+v/2)*t)/vol
    delta = np.exp(-q*t)*ndtr(h)
    return np.column_stack((delta-k/s*np.exp(-r*t)*ndtr(h-vol),delta))


def kernel(a,b,logs,kind,gradient=False):
    """k and optionally the coefficient -2 dk/d(squared ARD distance)."""
    lengths = np.exp(logs[2:])
    r2 = cdist(a/lengths,b/lengths,'sqeuclidean')
    amp = np.exp(2*logs[0])
    if kind=='rbf':
        cov = amp*np.exp(-.5*r2)
        coeff = cov
    elif kind=='matern52':
        u = np.sqrt(5*r2)
        part = amp*np.exp(-u)
        cov = part*(1+u+u*u/3)
        coeff = (5/3)*part*(1+u)
    else:
        raise ValueError(kind)
    return (cov,coeff) if gradient else cov


def factor(cov,noise):
    """Observation noise and numerical jitter are tracked separately."""
    n = len(cov)
    scale = np.trace(cov)/n
    if not np.isfinite(scale) or scale<=0 or noise<0:
        raise ValueError('Invalid diagonal')
    for count,relative in enumerate(JITTER):
        adjusted = cov.copy()
        adjusted.flat[::n+1] += noise+relative*scale
        try:
            return cholesky(adjusted,lower=True,check_finite=True),relative,count
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError('All three registered Cholesky attempts failed')


def likelihood(logs,x,y,kind):
    """Negative marginal log likelihood and analytic gradient in log coordinates."""
    cov,coeff = kernel(x,x,logs,kind,True)
    noise = np.exp(2*logs[1])
    L,eps,bad = factor(cov,noise)
    alpha = cho_solve((L,True),y,check_finite=False)
    value = .5*y@alpha + np.log(L.diagonal()).sum() + .5*len(x)*np.log(2*np.pi)
    w = cho_solve((L,True),np.eye(len(x)),check_finite=False)-np.outer(alpha,alpha)
    grad = [(w*cov).sum()+eps*cov[0,0]*w.trace(), noise*w.trace()]
    for col,length in zip(x.T,np.exp(logs[2:]),strict=True):
        grad.append(.5*np.sum(w*coeff*((col[:,None]-col)/length)**2))
    return value,np.asarray(grad),bad


class Exact:
    """Separate exact scalar likelihoods: no joint derivative observation matrix."""

    def __init__(self,x,y,kind='matern52',iterations=20):
        self.kind = kind
        self.x = np.asarray(x,dtype=float)
        y = np.asarray(y,dtype=float)
        if (self.x.ndim!=2 or y.shape!=(len(self.x),) or not len(y) or
                not np.isfinite(self.x).all() or not np.isfinite(y).all()):
            raise ValueError('Invalid GP input')
        self.bias = float(np.mean(y))
        self.unit = max(float(np.std(y)),1e-10)
        y = (y-self.bias)/self.unit
        self.failures = 0
        self.calls = 0

        def loss(logs):
            value,gradient,bad = likelihood(logs,self.x,y,kind)
            self.calls += 1
            self.failures += bad
            return value,gradient

        self.logs = np.r_[0.,-6.,np.zeros(self.x.shape[1])]
        self.status = 'fixed (fixture only)'
        self.converged = False
        if iterations:
            result = minimize(loss,self.logs,jac=True,method='L-BFGS-B',
                              bounds=[(-4,4),(-14,0)]+[(-4,4)]*self.x.shape[1],
                              options=dict(maxiter=iterations,ftol=1e-8))
            self.logs = result.x
            self.status = str(result.message)
            self.converged = bool(result.success)
        K = kernel(self.x,self.x,self.logs,self.kind)
        self.L,self.jitter,bad = factor(K,np.exp(2*self.logs[1]))
        self.failures += bad
        self.alpha = cho_solve((self.L,True),y,check_finite=False)
        self.nll = float(.5*y@self.alpha+np.log(self.L.diagonal()).sum()+.5*len(y)*np.log(2*np.pi))

    def info(self):
        return dict(n=len(self.x),matrix_bytes=self.L.nbytes,log_parameters=json.dumps(self.logs.tolist()),
                    noise_sd=self.unit*np.exp(self.logs[1]),relative_jitter=self.jitter,
                    failed_cholesky=self.failures,standardized_log_likelihood=-self.nll,
                    converged=self.converged,exit=self.status,evaluations=self.calls)

    def predict(self,z,derivative=None,observation=False):
        """Return marginal mean and standard deviation, on the training target scale."""
        if derivative is None:
            k = kernel(z,self.x,self.logs,self.kind)
            prior = np.exp(2*self.logs[0])+int(observation)*np.exp(2*self.logs[1])
        else:
            if observation or derivative<=0:
                raise ValueError('Use a positive moneyness scale and a latent derivative')
            k,w = kernel(z,self.x,self.logs,self.kind,True)
            # d[S f(log(K/S))]/dS = f - df/dm, holding strike fixed.
            length = np.exp(self.logs[2])
            k = k+w*(z[:,None,0]-self.x[None,:,0])/(derivative*length**2)
            prior = np.exp(2*self.logs[0])*(1+(5/3 if self.kind=='matern52' else 1)/(length*derivative)**2)
        mean = self.bias+self.unit*(k@self.alpha)
        projected = solve_triangular(self.L,k.T,lower=True,check_finite=False)
        variance = prior-np.einsum('ij,ij->j',projected,projected)
        if np.min(variance,initial=0)<-1e-8*prior:
            raise ArithmeticError('Negative posterior variance')
        return mean,self.unit*np.sqrt(np.maximum(variance,0.))


class PriceGP:
    """Off-diagonal Greek information comes from differentiating the price posterior."""

    def __init__(self,x,calls,deltas,mean,kind,grid=False,iterations=20):
        x = physical(x)
        if grid and not np.all(x[:,[1,2,3,4,6,7,8,9]]==x[0,[1,2,3,4,6,7,8,9]]):
            raise ValueError('Only S and v0 may vary on a teaching grid')
        self.mean,self.grid = mean,grid
        self.fixed = x[0,[1,2,3,4,6,7,8,9]] if grid else None
        features = transform(x,grid)
        self.centre = features.mean(axis=0)
        self.width = features.std(axis=0)
        self.width[self.width<1e-12]=1.
        residual = np.column_stack((calls/x[:,0],deltas))-reference(x,mean)
        z = (features-self.centre)/self.width
        self.models = [Exact(z,y,kind,iterations) for y in residual.T]

    def predict(self,x,*,side='C',observation=False,chunk=256):
        x = physical(x)
        if side not in ('C','P') or type(chunk)!=int or chunk<=0:
            raise ValueError('Expected call or put and a positive chunk length')
        if self.grid and not np.all(x[:,[1,2,3,4,6,7,8,9]]==self.fixed):
            raise ValueError('Teaching model cannot predict another parameter surface')
        z = (transform(x,self.grid)-self.centre)/self.width
        base = reference(x,self.mean)
        pieces = []
        for i in range(0,len(x),chunk):
            sub = z[i:i+chunk]
            price,delta = self.models
            p,ps = price.predict(sub,observation=observation)
            d,ds = price.predict(sub,derivative=self.width[0])
            direct,sd = delta.predict(sub,observation=observation)
            dist = cdist(sub,price.x).min(axis=1)
            pieces.append(np.column_stack((p,ps,d,ds,direct,sd,dist)))
        out = np.concatenate(pieces)
        out[:,0] += base[:,0]
        out[:,:2] *= x[:,0,None]
        out[:,2] += base[:,1]
        out[:,4] += base[:,1]
        if side=='P':
            asset = np.exp(-x[:,4]*x[:,2])
            out[:,0] += x[:,1]*np.exp(-x[:,3]*x[:,2])-x[:,0]*asset
            out[:,[2,4]] -= asset[:,None]
        return out

    def __call__(self,x):
        pred = self.predict(x)
        return pred[:,0],pred[:,2]

    def control(self,x,bumps=(1e-4,5e-5,1e-5,2e-6)):
        """Spot changes only; evaluate the complete preprocessing and price again."""
        x=physical(x)
        delta=self(x)[1]
        out={}
        for h in bumps:
            if not 0<h<1:
                raise ValueError('Invalid relative spot step')
            up,down=x.copy(),x.copy()
            up[:,0]*=1+h
            down[:,0]*=1-h
            fd=(self(up)[0]-self(down)[0])/(2*h*x[:,0])
            out[h]=abs(fd-delta)
        return out


def paired_mask(frame):
    """Require usable labels for both sides of a pair. Never split a bad pair."""
    flag=np.asarray(frame['valid'])
    n=len(frame['X'])
    if flag.dtype.kind!='b' or flag.shape not in ((n,),(n,2)):
        raise ValueError('Expected a Boolean pair mask or two side flags')
    return flag.all(axis=1) if flag.ndim==2 else flag


def partitions(train,validation):
    """In-memory design only. No paths or retained evaluation handles accepted."""
    frames=[]
    for part,expected in ((train,'train'),(validation,'validation')):
        if not isinstance(part,dict):
            raise TypeError('Pass two in-memory development mappings')
        x = physical(part['X'])
        groups=np.asarray(part['group'])
        valid=paired_mask(part)
        if (groups.ndim!=1 or len(groups)!=len(x) or groups.dtype.kind not in 'iu' or
                valid.shape!=groups.shape or valid.dtype.kind!='b'):
            raise ValueError('Expected integer surface keys and a Boolean pair mask')
        if 'split' in part and (not np.asarray(part['split']).size or not np.all(np.asarray(part['split'])==expected)):
            raise ValueError('Development and validation only')
        if np.shape(part['pair'])!=(len(x),) or len(np.unique(part['pair']))!=len(x):
            raise ValueError('Duplicate option pair')
        p,d = [np.asarray(part[name],dtype=float) for name in ('price','delta')]
        if p.shape!=(len(x),2) or d.shape!=p.shape or not valid.any():
            raise ValueError('Keep both sides and require usable labels')
        if not np.isfinite(p[valid]).all() or not np.isfinite(d[valid]).all():
            raise ValueError('A valid label is not finite')
        stock = np.exp(-x[valid,4]*x[valid,2])
        forward = stock*x[valid,0]-x[valid,1]*np.exp(-x[valid,3]*x[valid,2])
        if not (np.allclose(p[valid,0]-p[valid,1],forward,atol=1e-4,rtol=0) and
                np.allclose(d[valid,0]-d[valid,1],stock,atol=1e-6,rtol=0)):
            raise ValueError('Labels violate parity')
        signatures = x[:,5:]
        _,first,match = np.unique(groups,return_index=True,return_inverse=True)
        if not np.array_equal(signatures,signatures[first[match.ravel()]]):
            raise ValueError('Inconsistent state inside a surface')
        frames.append((np.unique(groups),signatures[first]))
    (g,u),(h,v) = frames
    if len(np.intersect1d(g,h)) or len(np.unique(np.vstack((u,v)),axis=0))!=len(g)+len(h):
        raise ValueError('Repeated parameter group under same or different identifiers')
    if 'pair' in train and 'pair' in validation and np.intersect1d(train['pair'],validation['pair']).size:
        raise ValueError('The pair is present in both partitions')


def selected_ids(train,budget,seed=SEED):
    """Nested surface budgets with one uniformly drawn valid pair per available group."""
    key,mask = np.asarray(train['group']),paired_mask(train)
    candidates = np.unique(key[mask])
    if budget<1 or len(candidates)<budget:
        raise ValueError('Insufficient unique eligible groups')
    rng=np.random.default_rng(np.random.SeedSequence([seed,12,0,0,0]))
    order=rng.permutation(candidates)
    return np.array([rng.choice(np.flatnonzero((key==g)&mask)) for g in order[:budget]])


def lecture_grids(t):
    """K=100, mean reversion .1, theta=.15, xi=.1, rho=−.9 per lecture 10.

    The mesh ranges and spot transformation are declared design choices. The
    40-state line is extended at both ends; no coincident nodes are assumed.
    """
    if t not in (1.,.5,.1):
        raise ValueError('Separate lecture maturity required')
    def mesh(n,a,b):
        s,vol=np.meshgrid(np.linspace(a,b,n),np.linspace(.1,.55,n))
        return np.array([[v,100.,t,.002,0.,w*w,.1,.15,.1,-.9] for v,w in zip(s.flat,vol.flat,strict=True)])
    a,b=mesh(30,60,140),mesh(40,55,145)
    gap=cdist(transform(b,True),transform(a,True)).min(axis=1)
    tag=np.where(gap<1e-11,'coincident',np.where((b[:,0]<60)|(b[:,0]>140),'outside','inside'))
    return a,b,tag


def metrics(pred,truth,group,meta,summary,intervals):
    """Normal marginal log density; coverage is descriptive, not an iid test."""
    for quantity,j,k in QUANTITIES:
        n=len(pred)
        info=dict(**meta,quantity=quantity,n=n,surfaces=len(np.unique(group)),
                  interval='latent' if j==2 else 'observation')
        if not n:
            summary.append(info)
            for level in LEVELS:
                intervals.append(dict(**info,level=level,hits=0,coverage=np.nan,width=np.nan))
            continue
        err=pred[:,j]-truth[:,k]
        sd=pred[:,j+1]
        if np.any(sd<=0) or not np.isfinite(sd).all() or not np.isfinite(err).all():
            raise ArithmeticError('Degenerate interval or nonfinite prediction')
        summary.append(dict(**info,mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),
            log_score=(-.5*(err/sd)**2-np.log(sd)-.5*np.log(2*np.pi)).mean()))
        for level in LEVELS:
            radius=ndtri((1+level)/2)*sd
            hits=int(np.count_nonzero(abs(err)<=radius))
            intervals.append(dict(**info,level=level,hits=hits,coverage=hits/n,width=2*radius.mean()))


def assess(model,x,price,delta,group,key,summary,intervals,region=None):
    """Report true region runtimes including transformations for both option sides."""
    if region is None:
        spot_m=np.abs(np.log(x[:,1]/x[:,0]))
        near=cdist((transform(x)-model.centre)/model.width,model.models[0].x).min(axis=1)
        region={'near':near<1,'middle':(near>=1)&(near<2),'far':near>=2,
                'ATM':spot_m<=.03,'short':x[:,2]<=30/365}
    full=[]
    for side,j in [('C',0),('P',1)]:
        target=np.column_stack((price[:,j],delta[:,j]))
        for label,mask in {'all':np.ones(len(x),bool),**region}.items():
            tick=perf_counter()
            subset=model.predict(x[mask],side=side) if mask.any() else np.empty((0,len(COLUMNS)))
            elapsed=perf_counter()-tick
            metrics(subset,target[mask],group[mask],
                    dict(**key,side=side,region=label,predict_s=elapsed),summary,intervals)
            if side=='C' and label=='all':
                full=subset
    return full


def train_surface(x,price,delta,kind,mean,grid,iterations,fitlog,meta):
    clock,cpu=perf_counter(),process_time()
    try:
        model=PriceGP(x,price,delta,mean,kind,grid=grid,iterations=iterations)
    except np.linalg.LinAlgError:
        fitlog.append(dict(**meta,status='three Cholesky failures',failed_cholesky=len(JITTER)))
        raise
    wall,cost=perf_counter()-clock,process_time()-cpu
    import resource
    high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for label,m in zip(('price','direct_delta'),model.models,strict=True):
        fitlog.append(dict(**meta,label=label,fit_s=wall,fit_cpu=cost,
            process_high_water_bytes=int(high if sys.platform=='darwin' else high*1024),
            scalar_dimension=len(x),joint_dimension=0,**m.info()))
    return model,wall


def compare(train,validation,*,budgets=GROUPS,iterations=20,fixture=False):
    """Return private frames to the parent notebook, without reading any market files.

    Keep price selection fixed before looking at the varying-parameter diagnostics.
    One contract per group caps a scalar factor at 1,024 rows. Both sides share
    deterministic put-call parity. No joint derivative observations enter the fit.
    """
    partitions(train,validation)
    if not fixture:
        for frame,name in [(train,'train'),(validation,'validation')]:
            if 'split' not in frame:
                raise ValueError('Missing development role '+name)
            groups,counts=np.unique(frame['group'],return_counts=True)
            if not np.all(counts==16) or len(groups)!={'train':2800,'validation':600}[name]:
                raise ValueError('Expected the complete development surface design')
            if 'cell' not in frame or not np.array_equal(np.sort(frame['cell'][np.argsort(frame['group'])].reshape(-1,16),axis=1),
                                                          np.broadcast_to(np.arange(16),(len(groups),16))):
                raise ValueError('Missing maturity or strike cell')
    if not fixture and (tuple(budgets)!=GROUPS or iterations<=0):
        raise ValueError('Use registered development budgets')
    if (not len(budgets) or tuple(sorted(set(budgets)))!=tuple(budgets) or max(budgets)>1024
            or min(budgets)<1 or iterations<0):
        raise ValueError('Require increasing budgets of at most 1024 groups')
    examples=selected_ids(train,max(budgets))
    wanted=(max(budgets),'analytic','matern52')
    ids=np.flatnonzero(paired_mask(validation))
    x=validation['X'][ids]
    summary,intervals,ledger=[],[],[]
    nested=pd.DataFrame(dict(rank=np.arange(1,len(examples)+1),row=examples,group=train['group'][examples]))
    for n in budgets:
        rows=examples[:n]
        for kernel_name in KERNELS:
            for mean in MEANS:
                key=dict(panel='varying',groups=n,kernel=kernel_name,mean=mean,
                         model_id=f'price12-{n}-{kernel_name}-{mean}',fixture=fixture,
                         train_groups_available=len(np.unique(train['group'][paired_mask(train)])),
                         train_total=len(train['X']),train_invalid=int((~paired_mask(train)).sum()),
                         validation_total=len(validation['X']),validation_invalid=int((~paired_mask(validation)).sum()))
                model,elapsed=train_surface(train['X'][rows],train['price'][rows,0],train['delta'][rows,0],
                                            kernel_name,mean,False,iterations,ledger,key)
                pred=assess(model,x,validation['price'][ids],validation['delta'][ids],validation['group'][ids],
                            dict(**key,fit_s=elapsed),summary,intervals)
                if (n,mean,kernel_name)==wanted:
                    selected=model
                    validation_table=pd.DataFrame(pred,columns=COLUMNS)
                    validation_table.insert(0,'group',validation['group'][ids])
                    validation_table.insert(0,'source_row',ids)
                    validation_table['side']='C'
                del model
    return dict(model=selected,groups=nested,validation=validation_table,
                gp_accuracy=pd.DataFrame(summary),coverage=pd.DataFrame(intervals),fits=pd.DataFrame(ledger))


def lecture_experiment(labeler):
    """The caller supplies a synthetic label callback; this module never reads market quotes.

    labeler(X) returns separate [call, put] columns for price and physical delta.
    Each maturity has its own GP. Puts follow by discounted parity. This independent
    teaching panel must never be pooled with the uncertainty comparison.
    """
    grid,summary,intervals,ledger=[],[],[],[]
    for t in (1.,.5,.1):
        train,eval_x,region=lecture_grids(t)
        p,d=labeler(train)
        val_p,val_d=labeler(eval_x)
        if not all(np.isfinite(z).all() and z.shape==(len(x),2)
                   for x,y in [(train,(p,d)),(eval_x,(val_p,val_d))] for z in y):
            raise ArithmeticError('Incomplete teaching panel')
        key=dict(panel='lecture',model_id=f'price12-grid-{t}',mean='analytic',kernel='matern52',
                 groups=len(train),maturity=t)
        model,timing=train_surface(train,p[:,0],d[:,0],'matern52','analytic',True,20,ledger,key)
        pred=assess(model,eval_x,val_p,val_d,np.arange(len(eval_x)),dict(**key,fit_s=timing),
                    summary,intervals,{k:region==k for k in ('inside','outside','coincident')})
        grid.append(pd.DataFrame(dict(spot=eval_x[:,0],vol=np.sqrt(eval_x[:,5]),maturity=t,
            region=region,call=val_p[:,0],put=val_p[:,1],call_fit=pred[:,0],put_fit=pred[:,0]-
            eval_x[:,0]+100*np.exp(-.002*t),gradient=pred[:,2],direct=pred[:,4],delta=val_d[:,0])))
    return dict(grid=pd.concat(grid,ignore_index=True),gp_accuracy=pd.DataFrame(summary),
                coverage=pd.DataFrame(intervals),fits=pd.DataFrame(ledger))


def coverage_plot(table):
    """Separate reliability curves for the two kernels, two means and delta methods."""
    import matplotlib.pyplot as plt
    data=table[(table.panel=='varying')&(table.region=='all')&(table.side=='C')]
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout='constrained')
    for i,mean in enumerate(MEANS):
        for j,(quantity,_,_) in enumerate(QUANTITIES):
            ax=axes[i,j]
            target=data[(data['mean']==mean)&(data.quantity==quantity)]
            for (kind,n),part in target.groupby(['kernel','groups']):
                part=part.sort_values('level')
                ax.plot(part.level,part.coverage,marker='o',label=f'{kind}, {n}')
            ax.plot([0,1],[0,1],'--',color='grey')
            ax.set(title=mean+' / '+quantity,xlabel='Nominal coverage',ylabel='Observed coverage')
    axes[0,0].legend(fontsize=7)
    return fig
