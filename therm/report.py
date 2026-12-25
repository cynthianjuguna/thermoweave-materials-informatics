"""Build a six-page technical brief from the baseline analysis."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from matplotlib import get_data_path
from .informatics import read,col,subset
from .plots import BLUE,TEAL,GRAY,ORANGE
import numpy as np
import json

def run():
    for code,font in [('R','DejaVuSans'),('B','DejaVuSans-Bold')]:
        pdfmetrics.registerFont(TTFont(code,str(Path(get_data_path())/'fonts'/'ttf'/(font+'.ttf'))))
    pdf=Canvas('ThermoWeave_Report.pdf',pagesize=(595,842))
    pdf.setTitle('ThermoWeave | Heat flow through two-phase composites')
    pdf.setAuthor('ThermoWeave • AI-assisted computational research exercise')
    def line(x,y,s,size=10,color=BLUE,face='R'):
        pdf.setFont(face,size)
        pdf.setFillColor(color)
        pdf.drawString(x,y,s)
    def prose(y,body,size=10.3,color=BLUE):
        for s in simpleSplit(body,'R',size,505):
            line(45,y,s,size,color)
            y-=size*1.48
        return y
    def page(i,section,title,lead,stats,fig,caption,notes):
        pdf.setFillColor(BLUE)
        pdf.rect(0,790,595,52,fill=1,stroke=0)
        line(43,810,'THERMOWEAVE     /     MATERIALS INFORMATICS',10,'#FFFFFF','B')
        line(494,810,f'{i:02d}    /    06',10,'#9AE0DA','B')
        line(44,758,section.upper(),9,TEAL,'B')
        size=22
        while pdfmetrics.stringWidth(title,'B',size)>506:size-=1
        line(43,721,title,size,BLUE,'B')
        y=prose(694,lead,11)
        if y<620:raise ValueError(('lead',i))
        pdf.setFillColor('#EDF5F5')
        pdf.rect(43,553,509,62,fill=1,stroke=0)
        for colno,(v,k) in enumerate(stats):
            x=56+colno*169
            line(x,584,v,16,TEAL if colno!=2 else ORANGE,'B')
            line(x,565,k,8.4,BLUE)
        pdf.drawImage('figures/'+fig+'.png',42,279,511,253,preserveAspectRatio=True)
        y=prose(265,caption,8.9,GRAY)-14
        for label,body in notes:
            line(45,y,label,11,TEAL,'B')
            y=prose(y-18,body)-13
        if y<39:raise ValueError(('body',i,y))
        pdf.setStrokeColor('#AFCCCD')
        pdf.line(44,48,551,48)
        line(44,30,'AI-assisted simulation study   /   Synthetic structures   /   Dimensionless conductivity',8,GRAY)
        pdf.showPage()
    contrasts=read('paired')
    def pair(f):
        return subset(contrasts,phi=.5,contrast=16,family=f,axis='x')[0]
    a,b=pair('fibrous'),pair('layered')
    page(1,'01    Research question','How geometry redirects heat',
         'How much can orientation change heat transport without adding more conducting material? This study solves the same periodic conduction problem for three families of synthetic, two-phase structures.',
         [('144','Main material cases'),('432','Directional cell solves'),('36','Additional tilted cases')],
         'microstructure','Figure 1. Matched midplane slices at equal volume fractions and 16:1 contrast. Dark blue marks the conducting phase. The lower row shows flux magnitude under an x-directed load, using one shared scale.',
         [('Main result',f"At equal phase volumes, x-aligned structures raised mean x conductivity by {a['relative_percent']:.1f}% relative to isotropic structures. YZ layers reduced it by {abs(b['relative_percent']):.1f}%. Each comparison uses the same eight underlying noise fields."),
          ('What the numbers mean','Conductivity is relative to the low-conductivity phase. These are predictions for idealized digital composites. They do not establish performance for a specific alloy, polymer or manufactured part.')])
    page(2,'02    Computational experiment','Direction matters at fixed composition',
         'A filtered periodic Gaussian field defines each phase map. Ranking its voxels fixes the phase fraction exactly. Directional smoothing creates elongated or sheet-like regions without changing the amount of either phase.',
         [('32³','Voxels per main cell'),('25 / 50 / 75%','Conducting fraction'),('4:1 and 16:1','Phase conductivities')],
         'sweep','Figure 2. The shaded region spans the series and parallel conductivity bounds at contrast 16:1. Error bars show one sample standard deviation across the eight seeds. Lines connect sampled fractions.',
         [('Interpretation','An x-elongated network offers relatively continuous conducting paths along x. At equal volumes, it also lowers mean y conductivity by about 11.5% against the isotropic baseline. The best orientation depends on the direction of the applied gradient.'),
          ('A necessary distinction','The layered family is generated statistically. Its phases can interpenetrate, unlike the perfectly planar laminate used as an analytical test. A single finite isotropic sample can also have unequal diagonal components.')])
    page(3,'03    Paired comparisons','How consistent is the difference?',
         'Each line joins structures generated from the same random input. For each seed, the analysis subtracts the isotropic conductivity from the oriented value before estimating the uncertainty of the mean.',
         [(f"{a['isotropic']:.3f}",'Isotropic, x'),(f"{a['oriented']:.3f}",'X-aligned, x'),(f"{b['oriented']:.3f}",'YZ layers, x')],
         'paired','Figure 3. The colored dots are sample means. All three values above use contrast 16:1 and a conducting fraction of 0.5. Vertical scales differ across panels.',
         [('Paired 95% intervals',f"At 16:1 contrast, the estimated aligned difference was {a['difference']:+.3f} with interval [{a['low']:.3f}, {a['high']:.3f}]. The layered difference was {b['difference']:+.3f} with interval [{b['low']:.3f}, {b['high']:.3f}]."),
          ('Uncertainty boundary','Each interval uses seven degrees of freedom. These are pointwise t intervals for the chosen generator. The 432 directional responses share geometry and do not constitute 432 independent material samples.')])
    tensors=read('tensors')
    refs=read('reference')
    deriv=read('sensitivity')
    page(4,'04    Numerical verification','A small residual is only one check',
         'The matrix-free solver uses harmonic face conductivities, periodic boundaries and a Fourier-preconditioned conjugate-gradient iteration. A separate solver assembles a sparse incidence matrix and removes the constant mode by pinning one voxel.',
         [(f"{col(refs,'max_error').max():.2e}",'Max reference error'),(f"{col(tensors,'work_error').max():.2e}",'Max work mismatch'),(f"{col(deriv,'error').max():.2e}",'Max derivative error')],
         'verification','Figure 4. Left, residual history for one aligned sample. Right, successive tensor changes under voxel subdivision. Thin lines show three seeds per family. Thick lines show family medians.',
         [('What was checked','Perfect laminates test the two analytical limits. Random cells test the direct assembly. The solver also checks local balance, tensor symmetry and agreement between average flux and energy. Perturbing the phase contrast tests an analytical sensitivity.'),
          ('What remains unresolved','The median tensor change from 36 to 48 cells per edge was about 1.25% for the nine refinement examples. This is a successive-grid difference, not an error bound for the main 32³ ensemble.')])
    met=read('metrics')
    challenge=read('challenge')
    def score(model):return subset(met,scheme='seed',model=model)[0]['mae']
    error=lambda k: np.mean(abs(col(challenge,k)-col(challenge,'keff')))
    page(5,'05    Materials informatics','Predicting an unseen microstructure',
         'The surrogate predicts a location between physical conductivity bounds. Its features describe phase fraction, contrast, interface crossings, directional correlations and straight conducting paths. Regularization is selected inside each training fold.',
         [(f"{score('mix'):.3f}",'Composition MAE'),(f"{score('image'):.3f}",'Image MAE'),(f"{error('image'):.3f}",'Tilted image MAE')],
         'prediction','Figure 5. Left, predictions for held-out seeds. Right, mean absolute error under three evaluation designs. Seed and family comparisons use the main data. Tilted cases change several factors together.',
         [('Generalization stress test',f"At 9:1 contrast, the tilted cases use two new fractions and orientations of 30°, 45° and 60°. The image model still improves on the composition-only error of {error('mix'):.3f}, but its error rises relative to the held-out seed test."),
          ('What the model misses','It predicts diagonal entries only. A tilted structure can produce substantial transverse heat flow. Predicting a full positive-definite tensor under rotation would require a different model and validation protocol.')])
    page(6,'06    Design decision','Choosing a candidate under constraints',
         'Consider a screening exercise with the conducting fraction capped at 50%. Maximize the lowest x conductivity observed across eight seeds while monitoring the concentration of local flux. The phase contrast is 16:1.',
         [('50%','Candidate fraction'),('6.611','Minimum x conductivity'),('3.04','Flux concentration ratio')],
         'design','Figure 6. Rings mark designs that are nondominated across minimum conductivity, phase fraction and flux concentration. The curves connect the three discrete compositions only.',
         [('Decision within the sampled set','The 50% x-aligned design has the largest observed minimum under the fraction cap. The flux statistic averages the ratio of the 99th percentile to the spatial mean magnitude. It is a screening indicator and does not predict damage or failure.'),
          ('Next experiment','Before applying this choice, measure more independent structures and test interface resistance. Verify units and boundary conditions against a real specimen. The source package includes the selection table and suggested follow-up experiments.')])
    pdf.save()

if __name__=='__main__':
    run()
