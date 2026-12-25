import unittest
import numpy as np
from numpy.testing import assert_allclose as near
from therm.informatics import read,features,folds,col,ridge,predict,paired
from therm.challenge import fit

class InferenceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read('directions')

    def test_group_exclusion(self):
        for label in ('family','seed'):
            groups=col(self.rows,label)
            seen=[]
            for _,a,b in folds(groups):
                self.assertTrue(set(groups[a]).isdisjoint(groups[b]))
                seen.extend(b)
            self.assertEqual(sorted(seen),list(range(432)))

    def test_no_label_in_features(self):
        changed=[dict(row,keff=999.,p99_flux=-2.,mean_flux=0.,steps=0) for row in self.rows]
        near(features(self.rows,True),features(changed,True))

    def test_heldout_label_invariance(self):
        rows=self.rows
        changed=[dict(row,keff=row['series']+.1) if row['seed']==0 else row for row in rows]
        mask=col(rows,'seed')==0
        a,_=predict(rows,'seed',True)
        b,_=predict(changed,'seed',True)
        near(a[mask],b[mask],rtol=0,atol=1e-12)

    def test_admissible_predictions(self):
        for target in ('seed','family'):
            y,_=predict(self.rows,target,True)
            self.assertTrue(np.all((col(self.rows,'series')<=y)&(y<=col(self.rows,'parallel'))))

    def test_challenge_no_target_leak(self):
        challenge=read('challenge')
        a,_=fit(self.rows,challenge,True)
        b,_=fit(self.rows,[dict(row,keff=-1) for row in challenge],True)
        near(a,b)

    def test_unpaired_seeds_rejected(self):
        with self.assertRaises(ValueError):paired(self.rows[1:])

    def test_constant_columns(self):
        x=np.ones((6,2))
        near(ridge(x,np.arange(6.),np.arange(4),np.arange(4,6),1.),[1.5,1.5])
