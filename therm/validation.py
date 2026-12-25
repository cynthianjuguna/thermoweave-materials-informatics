"""Independent graph assembly, analytic laminates and discretization studies."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from .geometry import mask,FAMILIES
from .solver import solve,bounds
from .study import write

def assembled(k):
    """Build an edge-incidence matrix by enumeration. Pin node zero."""
    if k.size>4096:
        raise ValueError('Direct reference is restricted to small cells')
    row,col,val,weights,directions=[],[],[],[],[]
    for node in np.ndindex(k.shape):
        for axis in range(3):
            other=list(node)
            other[axis]=(node[axis]+1)%k.shape[axis]
            other=tuple(other)
            a,b=k[node],k[other]
            edge=len(weights)
            row.extend([edge,edge])
            col.extend([np.ravel_multi_index(node,k.shape),np.ravel_multi_index(other,k.shape)])
            val.extend([-1.,1.])
            weights.append(2*a*b/(a+b))
            directions.append(axis)
    D=coo_matrix((val,(row,col)),shape=(3*k.size,k.size)).tocsr()[:,1:]
    weights=np.array(weights)[:,None]
    B=np.eye(3)[directions]
    lhs=D.T @ D.multiply(weights)
    rhs=-D.T @ (weights*B)
    U=spsolve(lhs.tocsc(),rhs)
    return B.T @ (weights*(B+D@U))/k.size

def laminate(n,axis,r):
    k=np.ones((n,n,n))
    k[np.indices(k.shape)[axis]<n//2]=r
    ref=np.full(3,k.mean())
    ref[axis]=1/np.mean(1/k)
    return k,np.diag(ref)

def derivative(k,phase,result):
    """Stationarity removes derivatives of the cell solution from diagonal work."""
    grad=[]
    for i in range(3):
        b=np.roll(k,-1,i)
        da=2*(b**2*phase+k**2*np.roll(phase,-1,i))/(k+b)**2
        force=result.flux[:,i]/(2*k*b/(k+b))
        grad.append((da*force**2).mean(axis=(1,2,3)))
    return np.sum(grad,axis=0)

def run():
    root=Path('results')
    root.mkdir(exist_ok=True)
    refs=[]
    for j in range(3):
        for r in [1.,4.,16.,64.]:
            k,target=laminate(8,j,r)
            error=abs(solve(k).tensor-target).max()
            refs.append(dict(check='laminate',axis=j,contrast=r,max_error=error))
    for s in range(4):
        k=np.random.default_rng(s).uniform(1,16,(5,6,7))
        error=abs(solve(k).tensor-assembled(k)).max()
        refs.append(dict(check='direct',axis=s,contrast=16,max_error=error))
    write(root/'reference.csv',refs)
    if max(r['max_error'] for r in refs)>1e-7:
        raise ArithmeticError('Reference solver mismatch')
    refinements=[]
    sensitivities=[]
    for fam in FAMILIES:
        for s in range(3):
            p=mask(12,s,fam,.5)
            previous=None
            for f in (1,2,3,4):
                vox=p.repeat(f,0).repeat(f,1).repeat(f,2)
                k=np.where(vox,16.,1.)
                K=solve(k).tensor
                error='' if previous is None else np.linalg.norm(K-previous)/np.linalg.norm(K)
                refinements.append(dict(family=fam,seed=s,n=12*f,relative_change=error,
                                        Kxx=K[0,0],Kyy=K[1,1],Kzz=K[2,2]))
                previous=K
            k=np.where(p,16.,1.)
            h=.001
            analytic=derivative(k,p,solve(k,rtol=1e-11))
            difference=(solve(k+h*p,1e-11).tensor-solve(k-h*p,1e-11).tensor)/(2*h)
            for j in range(3):
                sensitivities.append(dict(family=fam,seed=s,axis=j,analytic=analytic[j],
                                          finite_difference=difference[j,j],
                                          error=abs(analytic[j]-difference[j,j])))
    if max(r['error'] for r in sensitivities)>1e-7:
        raise ArithmeticError('Sensitivity disagreement')
    write(root/'refinement.csv',refinements)
    write(root/'sensitivity.csv',sensitivities)

if __name__=='__main__':
    run()
