"""Independent stress test. No challenge label participates in model selection."""
import numpy as np
from scipy.special import expit,logit
from scipy.fft import fftn,ifftn
from .geometry import descriptors
from .solver import solve,bounds
from .informatics import read,col,features,ridge,folds
from .study import write

def tilted(n,seed,phi,angle):
    rng=np.random.default_rng([912513,n,seed])
    coords=np.meshgrid(*([np.fft.fftfreq(n)]*3),indexing='ij')
    t=np.deg2rad(angle)
    x,y,z=coords
    u=x*np.cos(t)+y*np.sin(t)
    v=-x*np.sin(t)+y*np.cos(t)
    d=(2.6*u)**2+v**2+z**2
    response=np.exp(-.5*(2*np.pi*n/24)**2*d)
    # Enforce conjugate symmetry explicitly on even-grid Nyquist planes.
    neg=(-np.arange(n))%n
    response=.5*(response+response[np.ix_(neg,neg,neg)])
    a=ifftn(fftn(rng.normal(size=(n,n,n)))*response).real
    indices=np.argsort(a.ravel(),kind='stable')
    phase=np.zeros(n**3,dtype=bool)
    phase[indices[-round(phi*n**3):]]=True
    return phase.reshape(a.shape)

def fit(train,target,geometry):
    x=features(train,geometry)
    y=col(train,'keff')
    lower,upper=col(train,'series'),col(train,'parallel')
    z=logit(np.clip((y-lower)/(upper-lower),1e-8,1-1e-8))
    scores={}
    for a in [.01,.1,1.,10.,100.]:
        errors=[]
        for _,tr,te in folds(col(train,'seed')):
            p=lower[te]+(upper[te]-lower[te])*expit(ridge(x,z,tr,te,a))
            errors.extend(abs(p-y[te]))
        scores[a]=np.mean(errors)
    best=min(scores,key=scores.get)
    stacked=np.vstack([x,features(target,geometry)])
    pred=ridge(stacked,z,np.arange(len(x)),np.arange(len(x),len(stacked)),best)
    lo,hi=col(target,'series'),col(target,'parallel')
    return lo+(hi-lo)*expit(pred),best

def run():
    train=read('directions')
    challenge=[]
    for s in range(6):
        for p in [.375,.625]:
            for angle in [30,45,60]:
                phase=tilted(32,s,p,angle)
                k=np.where(phase,9.,1.)
                lo,hi=bounds(k)
                sol=solve(k)
                if max(sol.residual,sol.work_error,sol.reciprocity)>1e-7:
                    raise ArithmeticError('Invalid challenge solution')
                for j,d in enumerate(descriptors(phase)):
                    challenge.append(dict(seed=s,angle=angle,phi=p,contrast=9,axis='xyz'[j],
                                          **d,series=lo,parallel=hi,keff=sol.tensor[j,j],
                                          Kxy=sol.tensor[0,1]))
    for geo,model in [(False,'mix'),(True,'image')]:
        values,alpha=fit(train,challenge,geo)
        for row,y in zip(challenge,values):
            row[model]=y
            row[model+'_alpha']=alpha
        print(model,alpha,np.mean(abs(values-col(challenge,'keff'))))
    write('results/challenge.csv',challenge)

if __name__=='__main__':
    run()
