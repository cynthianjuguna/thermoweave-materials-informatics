"""Full factorial study. One deterministic numerical problem per output file."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np
from .geometry import FAMILIES,mask,descriptors
from .solver import solve,bounds

GRID=32
FRACTIONS=(.25,.5,.75)
CONTRASTS=(4,16)

def design():
    return list(product(range(8),FAMILIES,FRACTIONS,CONTRASTS))

def key(case):
    sample,family,phi,r=case
    return f's{sample:02}_{family}_p{round(100*phi):02}_r{r:02}'

def write(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run_case(case,n,folder):
    sample,family,phi,r=case
    phase=mask(n,sample,family,phi)
    k=np.where(phase,float(r),1.)
    result=solve(k)
    K=result.tensor
    lo,hi=bounds(k)
    eig=np.linalg.eigvalsh((K+K.T)/2)
    if eig[0]<lo-1e-7 or eig[-1]>hi+1e-7 or max(result.residual,result.reciprocity,result.work_error)>1e-7:
        raise ArithmeticError(f'Validation failed for {key(case)}')
    desc=descriptors(phase)
    rows=[]
    for j,axis in enumerate('xyz'):
        local=np.linalg.norm(result.flux[j],axis=0)
        rows.append(dict(case=key(case),seed=sample,family=family,phi=phase.mean(),
                         contrast=r,axis=axis,**desc[j],keff=K[j,j],series=lo,parallel=hi,
                         p99_flux=np.percentile(local,99),mean_flux=local.mean(),
                         steps=len(result.histories[j])-1))
    diag=dict(case=key(case),residual=result.residual,reciprocity=result.reciprocity,
              work_error=result.work_error,min_eig=eig[0],max_eig=eig[-1],
              anisotropy=eig[-1]/eig[0],**{f'K{i}{j}':K[i,j] for i in range(3) for j in range(3)})
    name=folder/'fields'/key(case)
    np.savez_compressed(name,phase=phase,corrector=result.correctors.astype('f4'),
                        flux=result.flux.astype('f4'),tensor=K,contrast=r)
    return rows,diag,result.histories

def run(quick=False):
    out=Path('quick' if quick else '.')
    for folder in ['fields','results']:
        (out/folder).mkdir(exist_ok=True,parents=True)
    rows,checks,histories=[],[],{}
    cases=design() if not quick else [(0,m,.5,4) for m in FAMILIES]
    for i,case in enumerate(cases):
        part,diag,h=run_case(case,16 if quick else GRID,out)
        rows.extend(part)
        checks.append(diag)
        histories[key(case)]=h
        if i%6==0:print(i+1,len(cases),key(case),flush=True)
    write(out/'results/directions.csv',rows)
    write(out/'results/tensors.csv',checks)
    (out/'results/residuals.json').write_text(json.dumps(histories,indent=1))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    run(parser.parse_args().quick)
