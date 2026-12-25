"""Leakage-aware evaluation of a physically constrained morphology surrogate."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.stats import t
from .study import write,FRACTIONS,CONTRASTS
from .geometry import FAMILIES

def read(name):
    with open(Path('results')/(name+'.csv')) as f:
        return [{k:(v if k in ('family','axis','case','check','model','scheme','held','unit') or v==''
                    else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]

def col(rows,name):
    return np.asarray([r[name] for r in rows])

def subset(rows,**criteria):
    return [r for r in rows if all(r[k]==v for k,v in criteria.items())]

def features(rows,geometry):
    p=col(rows,'phi')-.5
    c=np.log(col(rows,'contrast'))/np.log(4)-1.5
    X=[p,c,p*p,p*c,c*p*p]
    if geometry:
        for key in ('interface','transverse','corr1','corr3','corr6','cross3','straight'):
            z=col(rows,key)
            X.extend([z,z*c,z*p,z*z])
    return np.column_stack(X)

def folds(group):
    for label in np.unique(group):
        yield label,np.flatnonzero(group!=label),np.flatnonzero(group==label)

def ridge(X,y,train,test,alpha):
    # Fit both normalization and intercept strictly on the current training split.
    center=X[train].mean(0)
    scale=X[train].std(0)
    scale[scale<1e-10]=1.
    a=(X[train]-center)/scale
    b=(X[test]-center)/scale
    mean=y[train].mean()
    coef=np.linalg.solve(a.T@a+alpha*np.eye(a.shape[1]),a.T@(y[train]-mean))
    return mean+b@coef

def predict(rows,scheme,geometry):
    X=features(rows,geometry)
    y=col(rows,'keff')
    lo,hi=col(rows,'series'),col(rows,'parallel')
    target=logit(np.clip((y-lo)/(hi-lo),1e-8,1-1e-8))
    groups=col(rows,scheme)
    seeds=col(rows,'seed')
    prediction=np.full(len(y),np.nan)
    tuning=[]
    for label,tr,te in folds(groups):
        scores={}
        for alpha in (.01,.1,1.,10.,100.):
            errors=[]
            for _,a,b in folds(seeds[tr]):
                fit,val=tr[a],tr[b]
                z=ridge(X,target,fit,val,alpha)
                estimates=lo[val]+(hi[val]-lo[val])*expit(z)
                errors.extend(abs(estimates-y[val]))
            scores[alpha]=float(np.mean(errors))
        best=min(scores,key=scores.get)
        pred=ridge(X,target,tr,te,best)
        prediction[te]=lo[te]+(hi[te]-lo[te])*expit(pred)
        tuning.append(dict(scheme=scheme,model='image' if geometry else 'mix',
                           held=label,alpha=best,validation_mae=scores[best],
                           test_mae=np.mean(abs(prediction[te]-y[te])),n=len(te)))
    if not np.isfinite(prediction).all():
        raise ArithmeticError("Unassigned predictions")
    return prediction,tuning

def interval(values):
    values=np.asarray(values)
    half=t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
    return values.mean(),values.mean()-half,values.mean()+half

def paired(rows):
    results=[]
    for p in FRACTIONS:
        for r in CONTRASTS:
            for fam in ('fibrous','layered'):
                for axis in 'xyz':
                    base=subset(rows,phi=p,contrast=r,axis=axis)
                    def vector(label):
                        v=sorted(subset(base,family=label),key=lambda x:x['seed'])
                        if [row['seed'] for row in v]!=list(range(8)):
                            raise ValueError('Unpaired seed grid')
                        return col(v,'keff')
                    ref,other=vector('isotropic'),vector(fam)
                    diff,low,high=interval(other-ref)
                    results.append(dict(phi=p,contrast=r,family=fam,axis=axis,
                                        isotropic=ref.mean(),oriented=other.mean(),
                                        difference=diff,low=low,high=high,
                                        relative_percent=100*diff/ref.mean()))
    return results

def run():
    rows=read('directions')
    if len(rows)!=432:raise ValueError('Expected complete design')
    write('results/paired.csv',paired(rows))
    y=col(rows,'keff')
    predictions=[]; tuning=[]; metrics=[]
    for scheme in ['seed','family']:
        models={'midpoint':(col(rows,'series')+col(rows,'parallel'))*.5}
        for geometry in [False,True]:
            name='image' if geometry else 'mix'
            models[name],trials=predict(rows,scheme,geometry)
            tuning.extend(trials)
        for name,pred in models.items():
            err=pred-y
            metrics.append(dict(scheme=scheme,model=name,mae=np.mean(abs(err)),
                                rmse=np.sqrt(np.mean(err**2)),max_abs=abs(err).max(),
                                mape=100*np.mean(abs(err)/y),
                                r2=1-np.sum(err**2)/np.sum((y-y.mean())**2)))
        for i,row in enumerate(rows):
            predictions.append(dict(scheme=scheme,case=row['case'],axis=row['axis'],
                                    family=row['family'],seed=row['seed'],truth=y[i],
                                    **{name:pred[i] for name,pred in models.items()}))
    write('results/predictions.csv',predictions)
    write('results/metrics.csv',metrics)
    write('results/folds.csv',tuning)
    trade=[]
    for fam in FAMILIES:
        for p in FRACTIONS:
            group=subset(rows,family=fam,phi=p,axis='x',contrast=16)
            v=col(group,'keff')
            heat=col(group,'p99_flux')/col(group,'mean_flux')
            trade.append(dict(family=fam,phi=p,Kxx=v.mean(),worst_Kxx=v.min(),
                              flux_concentration=heat.mean(),ratio=v.mean()/p))
    for i,a in enumerate(trade):
        def vector(b):return np.array([-b['worst_Kxx'],b['phi'],b['flux_concentration']])
        a['nondominated']=int(not any(np.all(vector(b)<=vector(a)) and
                          np.any(vector(b)<vector(a)) for b in trade))
    write('results/designs.csv',trade)

if __name__=='__main__':
    run()
