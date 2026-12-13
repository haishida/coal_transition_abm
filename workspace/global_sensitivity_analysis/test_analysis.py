"""Known orthogonal functions, degenerate response, correlated seed errors."""
import unittest

import numpy as np

from analysis import components, distributions, finite, scores


class FactorialTests(unittest.TestCase):
    def test_analytic_projection(self):
        for label, w in distributions():
            z = np.arange(10.)
            axes = [(z-v@z)/np.sqrt(v@((z-v@z)**2)) for v in w]
            a,b,c = np.ix_(*axes)
            for terms in ([2,3,4,0,0,0,0],[2,3,4,5,6,7,8]):
                with self.subTest(label=label,terms=terms):
                    x = 21 + sum(k*v for k,v in zip(terms,(a,b,c,a*b,a*c,b*c,a*b*c)))
                    m = np.repeat(x[None,...,None],6,axis=-1)
                    report, checks = scores(m,np.ones_like(m),w,True)
                    np.testing.assert_allclose(report[0,5:12,0],np.square(terms),atol=1e-11)
                    np.testing.assert_allclose(report[0,0,0],sum(np.square(terms))+1)
                    self.assertTrue(checks)

    def test_constant_response(self):
        for _, w in distributions():
            m = np.full((1,10,10,10,6),17.)
            report, _ = scores(m,np.zeros_like(m),w,True)
            np.testing.assert_array_equal(report[:,0:3],0)
            self.assertTrue(np.isnan(report[:,12:25]).all())

    def test_shared_seed_shift(self):
        _,w = next(distributions())
        a=np.arange(10.)[None,:,None,None,None]
        y=np.broadcast_to(a+np.arange(1.,7.)[:,None,None,None,None],(6,10,10,10,6))
        corrected=finite(y,w)
        for r in corrected:
            self.assertAlmostEqual(r["paired_bias"],0,places=12)
            self.assertGreater(r["independent_bias"],0)
            self.assertAlmostEqual(r["observed"],r["split_cross_product"],places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
