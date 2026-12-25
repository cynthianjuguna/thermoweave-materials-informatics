"""Generate matched fixed-volume binary composites and measure image features."""
import numpy as np
from scipy.fft import rfftn,irfftn

FAMILIES={'isotropic':(1.,1.,1.),'fibrous':(2.6,1.,1.),'layered':(1.,2.6,2.6)}
SEED=721903

def mask(n,sample,family,fraction):
    if n<6 or family not in FAMILIES or not 0 < fraction < 1:
        raise ValueError('Bad morphology settings')
    rng=np.random.default_rng([SEED,n,sample])
    white=rng.normal(size=(n,n,n))
    scales=np.asarray(FAMILIES[family])*n/24
    freq=[2*np.pi*s*np.fft.fftfreq(n) for s in scales]
    freq[-1]=freq[-1][:n//2+1]
    response=np.exp(-.5*sum(np.ix_(*(f*f for f in freq))))
    field=irfftn(rfftn(white)*response,s=white.shape)
    count=round(field.size*fraction)
    if not 0<count<field.size:
        raise ValueError('Fraction unresolvable')
    order=np.argsort(-field.ravel(),kind='stable')
    out=np.zeros(field.size,dtype=bool)
    out[order[:count]]=True
    return out.reshape(field.shape)

def descriptors(phase):
    """Image features only. Each vector is aligned with a driving direction."""
    phi=phase.mean()
    boundary=np.array([(phase!=np.roll(phase,1,i)).mean() for i in range(3)])
    centered=phase.astype(float)-phi
    denom=phi*(1-phi)
    ac=np.array([[np.mean(centered*np.roll(centered,d,i))/denom
                  for d in (1,3,6)] for i in range(3)])
    paths=np.array([phase.all(axis=i).mean() for i in range(3)])
    return [dict(interface=boundary[i],transverse=(boundary.sum()-boundary[i])/2,
                 corr1=ac[i,0],corr3=ac[i,1],corr6=ac[i,2],
                 cross3=(ac[:,1].sum()-ac[i,1])/2,straight=paths[i]) for i in range(3)]
