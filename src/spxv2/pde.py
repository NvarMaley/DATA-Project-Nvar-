"""Independent log-spot Heston finite differences. OpenAI Codex assisted."""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import CubicSpline

HV = .5 + np.sqrt(3)/6


def operators(o, nx, nv, scale):
    x = np.linspace(-scale, scale, nx+1)
    v = np.linspace(0, .8*scale, nv+1)
    dx, dv = x[1]-x[0], v[1]
    def stencil(n, h):
        first = sp.diags([-1., 1.], [-1, 1], shape=(n,n), format='lil')/(2*h)
        second = sp.diags([1., -2., 1.], [-1,0,1], shape=(n,n), format='lil')/h**2
        for i in (0,n-1):
            first[i,:] = 0
            second[i,:] = 0
        return first, second
    dx1, dx2 = stencil(nx+1,dx)
    dv1, dv2 = stencil(nv+1,dv)
    dv1[0,:3] = np.array([-3.,4.,-1.])/(2*dv)
    dv1[-1,-3:] = np.array([1.,-4.,3.])/(2*dv)
    mask = sp.diags(np.r_[0.,np.ones(nx-1),0.])
    var = sp.diags(v)
    mixed = sp.kron(o.rho*o.xi*var @ dv1, dx1, format='csr')
    spot = (sp.kron(sp.diags(o.r-o.q-v/2),dx1) + sp.kron(var/2,dx2)
            - o.r*sp.kron(sp.eye(nv+1),mask)).tocsr()
    variance = sp.kron(sp.diags(o.kappa*(o.theta-v)) @ dv1 +
                       .5*o.xi**2*var @ dv2,mask,format='csr')
    return x,v,mixed,spot,variance


def solve(o, nx, nv, nt, scale=1., damp=False):
    x,v,mixed,a,b = operators(o,nx,nv,scale)
    dt = o.t/nt
    s = o.strike*np.exp(x)
    sign = 1 if o.side=='C' else -1
    u = np.tile(np.maximum(sign*(s-o.strike),0.),nv+1)
    def impose(y,t):
        ends = np.maximum(sign*(s[[0,-1]]*np.exp(-o.q*t)-o.strike*np.exp(-o.r*t)),0.)
        y.reshape(len(v),len(x))[:,[0,-1]] = ends
        return y
    identity = sp.eye(len(u),format='csc')
    step = HV*dt
    lx = splu((identity-step*a).tocsc(),permc_spec='NATURAL')
    # Transpose the storage order to put variance lines next to each other.
    perm = np.arange(len(u)).reshape(len(v),len(x)).T.flatten()
    lv = splu((identity-step*b[perm,:][:,perm]).tocsc(),permc_spec='NATURAL')
    def sweep(y,anchor,t):
        z = lx.solve(impose(y-step*(a@anchor),t))
        out = np.empty_like(z)
        out[perm] = lv.solve((z-step*(b@anchor))[perm])
        return out
    def total(y):
        return mixed@y + a@y + b@y
    if damp:
        implicit = splu((identity-dt/2*(mixed+a+b)).tocsc())
        for half in (1,2):
            u = implicit.solve(impose(u,half*dt/2))
    for i in range(int(damp),nt):
        t = (i+1)*dt
        predictor = u + dt*total(u)
        first = sweep(predictor,u,t)
        u = sweep(predictor + .5*dt*total(first-u),first,t)
        if not np.isfinite(u).all():
            raise ArithmeticError('Nonfinite ADI surface')
    return x,v,u.reshape(len(v),len(x))


def extract(grid,spot,strike,variance):
    x,v,u = grid
    z = np.log(spot/strike)
    if not (x[0]<z<x[-1] and v[0]<=variance<=v[-1]):
        raise ValueError('Outside PDE grid')
    line = CubicSpline(v,u)(variance)
    curve = CubicSpline(x,line)
    return float(curve(z)),float(curve(z,1)/spot)
