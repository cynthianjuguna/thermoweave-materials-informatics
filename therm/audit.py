"""Validate all archive members, their metadata, physical residuals and identities."""
from pathlib import Path
import json
import hashlib
import csv
import argparse
import numpy as np
from .solver import faces,adjoint,reconstruct,bounds
from .study import design,key,GRID
from .geometry import mask

def check(ok,message):
    if not ok:
        raise ValueError(message)

def audit(verify=False):
    folder=Path('fields')
    results=Path('results')
    sha=results/'sha256.json'
    files={p.name for p in folder.glob('*.npz')}
    check(files=={key(c)+'.npz' for c in design()},'inventory')
    with open(results/'tensors.csv') as f:
        table={r['case']:r for r in csv.DictReader(f)}
    digest={}
    worst=dict(reconstruction=0.,balance=0.,mean_error=0.,gauge=0.)
    for case in design():
        s,family,p,r=case
        path=folder/(key(case)+'.npz')
        digest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as data:
            phase=data['phase']
            u=data['corrector'].astype(float)
            q=data['flux'].astype(float)
            K=data['tensor']
            check(data['contrast']==r and np.array_equal(phase,mask(GRID,s,family,p)),str(path))
            check(u.shape==(3,GRID,GRID,GRID) and q.shape==(3,*u.shape),str(path))
            check(all(np.isfinite(x).all() for x in (u,q,K)),str(path))
            source=table[key(case)]
            expected=np.array([[float(source[f'K{i}{j}']) for j in range(3)] for i in range(3)])
            check(np.allclose(expected,K,rtol=0,atol=1e-12),str(path))
            k=np.where(phase,float(r),1.)
            lo,hi=bounds(k)
            vals=np.linalg.eigvalsh((K+K.T)/2)
            check(vals.min()>=lo-1e-7 and vals.max()<=hi+1e-7,str(path))
            check(np.linalg.norm(K-K.T)/np.linalg.norm(K)<1e-7,str(path))
            rebuilt=reconstruct(faces(k),u)
            metrics=dict(reconstruction=np.linalg.norm(q-rebuilt)/np.linalg.norm(q),
                         balance=max(np.linalg.norm(adjoint(v))/np.linalg.norm(v) for v in q),
                         mean_error=abs(q.mean(axis=(2,3,4)).T-K).max(),
                         gauge=abs(u.mean(axis=(1,2,3))).max())
            for label,v in metrics.items():
                check(v<3e-6,f'{path}: {label}={v}')
                worst[label]=max(worst[label],float(v))
    report=dict(samples=len(files),loads=3*len(files),max_errors=worst,
                bytes=sum((folder/f).stat().st_size for f in files))
    if verify:
        check(digest==json.loads(sha.read_text()),'archive checksum mismatch')
    else:
        sha.write_text(json.dumps(digest,indent=2,sort_keys=True))
        (results/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    audit(p.parse_args().verify)
