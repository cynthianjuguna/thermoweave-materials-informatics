"""Conservative finite-volume cell problem with a periodic Poisson preconditioner."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.fft import rfftn, irfftn

@dataclass
class Solution:
    tensor: np.ndarray
    correctors: np.ndarray
    flux: np.ndarray
    histories: list
    residual: float
    reciprocity: float
    work_error: float

def faces(k):
    k = np.asarray(k, dtype=float)
    if k.ndim != 3 or min(k.shape) < 2 or not np.isfinite(k).all() or k.min() <= 0:
        raise ValueError("Require a finite positive 3D conductivity field")
    return np.stack([2/(1/k + 1/np.roll(k,-1,i)) for i in range(3)])

def gradient(v):
    return np.stack([np.roll(v,-1,i)-v for i in range(3)])

def adjoint(f):
    """Transpose of the forward difference on a periodic grid."""
    return sum(np.roll(f[i],1,i)-f[i] for i in range(3))

def apply(a,v):
    result=np.zeros_like(v)
    for i in range(3):
        d=a[i]*(v-np.roll(v,-1,i))
        result+=d-np.roll(d,1,i)
    return result

@lru_cache(maxsize=12)
def inverse_symbol(shape):
    modes=[4*np.sin(np.pi*np.fft.fftfreq(n))**2 for n in shape]
    modes[-1]=modes[-1][:shape[-1]//2+1]
    lam=sum(np.ix_(*modes))
    lam[0,0,0]=np.inf
    return 1/lam

def poisson(v):
    return irfftn(rfftn(v)*inverse_symbol(v.shape),s=v.shape)

def pcg(a,b,rtol=1e-8,maxiter=350):
    if not 0<rtol<1 or maxiter<1:
        raise ValueError("Invalid tolerance or iteration limit")
    b=b-b.mean()
    x=np.zeros_like(b)
    scale=np.linalg.norm(b)
    if scale==0:
        return x,[0.]
    r=b.copy()
    p=poisson(r)
    rz=np.vdot(r,p)
    history=[1.]
    for _ in range(maxiter):
        ap=apply(a,p)
        curvature=np.vdot(p,ap)
        if not curvature>0:
            raise ArithmeticError("Nonpositive search curvature")
        alpha=rz/curvature
        x+=alpha*p
        r-=alpha*ap
        history.append(float(np.linalg.norm(r)/scale))
        if history[-1] <= rtol:
            x-=x.mean()
            actual=np.linalg.norm(b-apply(a,x))/scale
            if actual>max(2*rtol,1e-12):
                raise ArithmeticError("Recursive residual drift")
            return x,history
        z=poisson(r)
        rz2=np.vdot(r,z)
        p=z+(rz2/rz)*p
        rz=rz2
    raise RuntimeError(f"PCG exceeded {maxiter} iterations, relative residual {history[-1]:g}")

def reconstruct(a,u):
    loads=np.eye(3).reshape(3,3,1,1,1)
    return a[None,...]*(loads+np.stack([gradient(v) for v in u]))

def solve(k,rtol=1e-8,maxiter=350):
    """Flux direction indexes tensor rows, unit driving load indexes columns."""
    a=faces(k)
    u,hist=[],[]
    for j in range(3):
        rhs=a[j]-np.roll(a[j],1,j)
        v,h=pcg(a,rhs,rtol,maxiter)
        u.append(v)
        hist.append(h)
    u=np.array(u)
    q=reconstruct(a,u)
    K=q.mean(axis=(2,3,4)).T
    norm=np.linalg.norm(K)
    energy=(q/a).reshape(3,-1) @ q.reshape(3,-1).T/u[0].size
    res=max(np.linalg.norm(adjoint(f))/np.linalg.norm(f) for f in q)
    return Solution(K,u,q,hist,float(res),float(np.linalg.norm(K-K.T)/norm),
                    float(np.linalg.norm(K-energy)/norm))

def bounds(k):
    k=np.asarray(k,float)
    return float(1/np.mean(1/k)),float(k.mean())
