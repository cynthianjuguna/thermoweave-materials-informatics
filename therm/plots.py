"""Generate publication figures from reduced tables and archived central slices."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from .geometry import FAMILIES
from .informatics import read,col,subset
from .study import key

BLUE='#143653'
ORANGE='#C05329'
TEAL='#00766D'
GRAY='#567082'
PALETTE=[BLUE,TEAL,ORANGE]
NAMES=['Isotropic','X-aligned','YZ layers']
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#A3B8C0','axes.labelcolor':BLUE,
                     'text.color':BLUE,'xtick.color':GRAY,'ytick.color':GRAY,
                     'font.size':10,'axes.titleweight':'bold','axes.titlelocation':'left',
                     'axes.titlepad':10,'axes.axisbelow':True})

def panels():
    f,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    for ax in axes:ax.grid(axis='y',color='#DFE7E8',lw=.7)
    return f,axes

def finish(fig,name):
    fig.savefig('figures/'+name+'.png',dpi=185)
    plt.close(fig)

def slices():
    case=[key((0,f,.5,16)) for f in FAMILIES]
    block={}
    for i,name in enumerate(case):
        with np.load('fields/'+name+'.npz') as z:
            block['phase'+str(i)]=z['phase'][:,:,16]
            block['flux'+str(i)]=np.linalg.norm(z['flux'][0],axis=0)[:,:,16]
    np.savez_compressed('results/slices.npz',**block)

def mosaic():
    if Path('fields').is_dir():slices()
    f,axs=plt.subplots(2,3,figsize=(9,5.3),layout='constrained')
    with np.load('results/slices.npz') as z:
        hi=max(z[f'flux{i}'].max() for i in range(3))
        for i in range(3):
            a,b=axs[:,i]
            a.imshow(z[f'phase{i}'].T,origin='lower',cmap=ListedColormap(['#D4E7E6',BLUE]),interpolation='nearest')
            a.set_title(NAMES[i],loc='center')
            m=b.imshow(z[f'flux{i}'].T,origin='lower',cmap='inferno',vmin=0,vmax=hi,interpolation='nearest')
            for ax in a,b:
                ax.set_xticks([]);ax.set_yticks([])
                for spine in ax.spines.values():spine.set_visible(False)
    axs[0,0].set_ylabel('Phase map')
    axs[1,0].set_ylabel('Flux magnitude')
    f.colorbar(m,ax=axs[1,:],shrink=.85,pad=.02,label='Relative flux')
    finish(f,'microstructure')

def sweep():
    data=read('directions')
    f,axs=panels()
    for ax,axis in zip(axs,'xy'):
        for fam,label,c in zip(FAMILIES,NAMES,PALETTE):
            a=subset(data,contrast=16,axis=axis,family=fam)
            xs=[.25,.5,.75]
            y=[col(subset(a,phi=x),'keff') for x in xs]
            ax.errorbar(xs,np.mean(y,axis=1),yerr=np.std(y,axis=1,ddof=1),
                        label=label,marker='o',color=c,capsize=3,lw=2)
        p=np.linspace(.22,.78)
        ax.fill_between(p,1/(1-p+p/16),1+15*p,color='#EDF2F4',zorder=-1)
        ax.set(xticks=xs,ylim=(0,13),xlabel='Conducting phase fraction')
        ax.set_title(f'Conductivity along {axis}')
        ax.legend(frameon=False,fontsize=9)
    finish(f,'sweep')

def contrasts():
    f,axs=panels()
    d=read('directions')
    for ax,r in zip(axs,[4,16]):
        for i in range(8):
            y=[subset(d,contrast=r,phi=.5,axis='x',seed=i,family=f)[0]['keff'] for f in FAMILIES]
            ax.plot(range(3),y,color='#BDD0D4',lw=1,marker='.',zorder=1)
        values=[col(subset(d,contrast=r,phi=.5,axis='x',family=f),'keff').mean() for f in FAMILIES]
        ax.scatter(range(3),values,color=PALETTE,s=56,zorder=3)
        ax.set_xticks(range(3),NAMES)
        ax.set_title(f'Phase contrast  {r} : 1')
        ax.set_ylabel('Relative conductivity along x')
        ax.margins(x=.15,y=.12)
    finish(f,'paired')

def verification():
    f,(a,b)=panels()
    import json
    h=json.loads(Path('results/residuals.json').read_text())
    for j,r in enumerate([4,16]):
        v=h[key((0,'fibrous',.5,r))][0]
        a.semilogy(range(len(v)),v,color=PALETTE[j+1],lw=2,label=f'{r} : 1')
    a.axhline(1e-8,color=BLUE,ls='--',lw=1,label='Stop threshold')
    a.set(title='Iterative solve',xlabel='PCG iteration',ylabel='Relative residual')
    a.legend(frameon=False,fontsize=9)
    rows=read('refinement')
    for fam,c,label in zip(FAMILIES,PALETTE,NAMES):
        dd=subset(rows,family=fam)
        for s in range(3):
            v=subset(dd,seed=s)[1:]
            b.plot([24,36,48],100*col(v,'relative_change'),color=c,alpha=.3)
        med=[np.median(col(subset(dd,n=n),'relative_change')) for n in (24,36,48)]
        b.plot([24,36,48],100*np.array(med),color=c,marker='o',label=label)
    b.set(xticks=[24,36,48],title='Fixed geometry refinement',xlabel='Cells per edge',
          ylabel='Change from prior grid (%)')
    b.legend(frameon=False,fontsize=9)
    finish(f,'verification')

def prediction():
    f,(a,b)=panels()
    d=subset(read('predictions'),scheme='seed')
    a.plot([1,13],[1,13],color=GRAY,ls='--')
    for fam,c,label in zip(FAMILIES,PALETTE,NAMES):
        v=subset(d,family=fam)
        a.scatter(col(v,'truth'),col(v,'image'),s=12,color=c,alpha=.6,label=label)
    a.set(title='Unseen random seeds',xlabel='Computed conductivity',ylabel='Image model prediction')
    a.legend(frameon=False,fontsize=9)
    scores=read('metrics')
    challenge=read('challenge')
    for m,c,label,dx in [('mix',BLUE,'Composition',-.18),('image',TEAL,'Image features',.18)]:
        errors=[subset(scores,model=m,scheme=k)[0]['mae'] for k in ('seed','family')]
        errors.append(abs(col(challenge,m)-col(challenge,'keff')).mean())
        bars=b.bar(np.arange(3)+dx,errors,width=.34,color=c,label=label)
        b.bar_label(bars,fmt='%.3f',padding=2,fontsize=8)
    b.set_title('Where predictions deteriorate')
    b.set(ylabel='Mean absolute error',ylim=(0,.51))
    b.set_xticks(range(3),['Seed','Family','Tilted'])
    b.legend(frameon=False,ncol=2,fontsize=8,loc='upper right')
    finish(f,'prediction')

def design():
    f,(a,b)=panels()
    d=read('designs')
    for fam,c,label in zip(FAMILIES,PALETTE,NAMES):
        rows=subset(d,family=fam)
        a.plot(col(rows,'phi'),col(rows,'worst_Kxx'),color=c,marker='o',label=label)
        b.plot(col(rows,'worst_Kxx'),col(rows,'flux_concentration'),color=c,marker='o',label=label)
        for r in rows:
            if r['nondominated']:
                b.scatter(r['worst_Kxx'],r['flux_concentration'],s=140,facecolors='none',edgecolors=c)
    a.set(title='Eight-sample minimum',xlabel='Conducting phase fraction',ylabel='Minimum x conductivity',xticks=[.25,.5,.75])
    a.legend(frameon=False,fontsize=9)
    b.set(title='Transport and concentration',xlabel='Minimum x conductivity',ylabel='Mean flux concentration')
    finish(f,'design')

def run():
    Path('figures').mkdir(exist_ok=True)
    for fn in [mosaic,sweep,contrasts,verification,prediction,design]:
        fn()

if __name__=='__main__':
    run()
