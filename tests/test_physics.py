import unittest
import numpy as np
from numpy.testing import assert_allclose as near
from therm.geometry import mask,descriptors,FAMILIES
from therm.solver import gradient,adjoint,poisson,apply,faces,solve,pcg,bounds
from therm.validation import assembled,derivative,laminate
from therm.challenge import tilted
from therm.study import design,key

class ThermalChecks(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(47)
        self.vol=self.rng.uniform(1,12,(6,7,8))

    def test_adjoint(self):
        q=self.rng.normal(size=(3,*self.vol.shape))
        near(np.vdot(gradient(self.vol),q),np.vdot(self.vol,adjoint(q)),atol=1e-11)

    def test_operator_form(self):
        a=faces(self.vol)
        v=self.rng.normal(size=self.vol.shape)
        near(apply(a,v),adjoint(a*gradient(v)),atol=1e-12)
        near(np.vdot(v,apply(a,v)),np.sum(a*gradient(v)**2),atol=1e-10)

    def test_periodic_nullspace(self):
        near(apply(faces(self.vol),np.ones_like(self.vol)),0)

    def test_fourier_inverse(self):
        for n in (7,8):
            v=self.vol[:,:,:n]
            a=faces(np.ones_like(v))
            near(poisson(apply(a,v)),v-v.mean(),atol=1e-12)

    def test_uniform(self):
        s=solve(np.full((4,5,6),3.5))
        near(s.tensor,3.5*np.eye(3),atol=1e-13)
        near(s.correctors,0)
        self.assertEqual(s.histories,[[0.],[0.],[0.]])

    def test_series_parallel(self):
        for axis in range(3):
            k,expected=laminate(9,axis,40.)
            near(solve(k).tensor,expected,atol=1e-10)

    def test_direct_assembly(self):
        near(solve(self.vol).tensor,assembled(self.vol),atol=1e-8,rtol=0)

    def test_scaling(self):
        a=solve(self.vol)
        b=solve(7*self.vol)
        near(b.tensor,7*a.tensor,atol=1e-8)
        near(a.correctors,b.correctors,atol=1e-8)

    def test_permutation(self):
        order=[1,2,0]
        a=solve(self.vol).tensor
        near(solve(self.vol.transpose(order)).tensor,a[np.ix_(order,order)],atol=1e-8)

    def test_translation(self):
        a=solve(self.vol)
        b=solve(np.roll(self.vol,3,1))
        near(b.tensor,a.tensor,atol=1e-9)
        near(b.correctors,np.roll(a.correctors,3,2),atol=1e-8)

    def test_bounds(self):
        r=solve(self.vol)
        lo,hi=bounds(self.vol)
        v=np.linalg.eigvalsh(r.tensor)
        self.assertTrue(lo<=v.min()<=v.max()<=hi)
        self.assertLess(max(r.reciprocity,r.work_error,r.residual),1e-7)
        near(r.correctors.mean(axis=(1,2,3)),0,atol=1e-13)

    def test_conductivity_monotonicity(self):
        change=solve(self.vol+(self.vol>8)*4).tensor-solve(self.vol).tensor
        self.assertGreaterEqual(np.linalg.eigvalsh(change).min(),-1e-10)

    def test_gradient_with_respect_to_phase_conductivity(self):
        m=self.vol>6
        k=1.+m*7
        d=derivative(k,m,solve(k,1e-11))
        numeric=np.diag(solve(k+m*.001).tensor-solve(k-m*.001).tensor)/.002
        near(d,numeric,atol=1e-7)

    def test_convergence_failure(self):
        with self.assertRaises(RuntimeError):
            solve(self.vol,maxiter=1)

    def test_invalid_input(self):
        for k in (np.zeros((3,3,3)), -self.vol, self.vol[0],self.vol*np.nan):
            with self.assertRaises(ValueError):solve(k)
        with self.assertRaises(ValueError):pcg(faces(self.vol),self.vol,0)

    def test_fixed_fraction(self):
        for fam in FAMILIES:
            a=mask(12,0,fam,.25)
            b=mask(12,0,fam,.75)
            self.assertEqual(a.mean(),.25)
            self.assertTrue(np.all(~a|b))
            self.assertTrue(np.array_equal(a,mask(12,0,fam,.25)))

    def test_straight_paths(self):
        k,_=laminate(10,0,5.)
        d=descriptors(k>1)
        near([x['straight'] for x in d],[0,.5,.5])
        near([x['interface'] for x in d],[.2,0,0])

    def test_catalog(self):
        self.assertEqual(len({key(c) for c in design()}),144)
        self.assertEqual(tilted(16,1,.375,30).mean(),.375)

if __name__=='__main__':
    unittest.main()
