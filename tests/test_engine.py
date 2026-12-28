import unittest
import tempfile
import numpy as np
from pathlib import Path
from barrierflow import DoubleWell, Controller, ResolutionError, simulate, reference
from barrierflow.cli import fixture, run_benchmark

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.m = DoubleWell()
        self.z = fixture(19, 8)
        self.t = np.linspace(0, 3, 16)

    def test_force_is_negative_energy_gradient(self):
        q = np.linspace(-1.5, 1.5, 13)
        p = np.zeros_like(q)
        eps = 1e-6
        h = lambda x:self.m.energy(np.column_stack((x,p)))
        np.testing.assert_allclose(self.m.force(q), -(h(q+eps)-h(q-eps))/(2*eps), atol=1e-9)

    def test_equilibria_and_validation(self):
        z = np.array([[-1.,0.],[0.,0.],[1.,0.]])
        result = simulate(self.m,z,self.t,controller=Controller())
        np.testing.assert_array_equal(result.states,np.broadcast_to(z,result.states.shape))
        self.assertTrue(np.all(result.crossings==0))
        with self.assertRaises(ValueError):
            simulate(self.m,self.z,[0,0])
        with self.assertRaises(ValueError):
            DoubleWell(mass=0)
        with self.assertRaises(ValueError):
            Controller(atol=0)

    def test_odd_symmetry(self):
        for c in (None, Controller()):
            a = simulate(self.m,self.z,self.t,controller=c)
            b = simulate(self.m,-self.z,self.t,controller=c)
            np.testing.assert_allclose(a.states,-b.states,atol=1e-13)
            np.testing.assert_array_equal(a.crossings,b.crossings)
            np.testing.assert_array_equal(a.refinements,b.refinements)

    def test_batch_partition_invariance(self):
        ctrl = Controller()
        a = simulate(self.m,self.z,self.t,controller=ctrl)
        for i in range(len(self.z)):
            b = simulate(self.m,self.z[i:i+1],self.t,controller=ctrl)
            np.testing.assert_allclose(a.states[:,i],b.states[:,0],atol=1e-13)
            self.assertEqual(a.work[i],b.work[0])

    def test_fixed_reversibility(self):
        result=simulate(self.m,self.z,self.t,substeps=4)
        last=result.final.copy(); last[:,1]*=-1
        back=simulate(self.m,last,self.t,substeps=4).final
        back[:,1]*=-1
        np.testing.assert_allclose(back,self.z,atol=1e-12)

    def test_second_order_convergence(self):
        r=reference(self.m,self.z,self.t)
        err=[]
        for k in (1,2,4):
            s=simulate(self.m,self.z,self.t,substeps=k)
            err.append(np.linalg.norm(s.states-r.states))
        self.assertGreater(err[0]/err[1],3.5)
        self.assertGreater(err[1]/err[2],3.5)

    def test_adaptive_accuracy_and_accounting(self):
        a=simulate(self.m,self.z,self.t,controller=Controller())
        r=reference(self.m,self.z,self.t)
        c=simulate(self.m,self.z,self.t)
        self.assertLess(np.linalg.norm(a.states-r.states),.05*np.linalg.norm(c.states-r.states))
        # Full binary recursion: total nodes = roots + 2 * rejected nodes.
        np.testing.assert_array_equal(a.work,4*(len(self.t)-1+2*a.refinements))
        self.assertGreater(a.refinements.sum(),0)

    def test_resolution_error_is_explicit(self):
        with self.assertRaises(ResolutionError):
            simulate(self.m,self.z,[0.,1.],controller=Controller(atol=1e-15,rtol=0,energy_tol=1e-15,max_depth=0))

    def test_near_separatrix_classification(self):
        e=np.array([-1e-4,-1e-5,-1e-6,1e-6,1e-5,1e-4])
        z=np.column_stack((-np.ones(len(e)),np.sqrt(2*(e+.25))))
        t=np.linspace(0,25,51)
        r=reference(self.m,z,t)
        a=simulate(self.m,z,t,controller=Controller(atol=1e-8,rtol=1e-8,energy_tol=1e-8))
        np.testing.assert_array_equal(r.crossings,[0,0,0,2,2,2])
        np.testing.assert_array_equal(a.crossings,r.crossings)
        self.assertLess(np.max(abs(self.m.energy(a.states)-e)),5e-7)
        coarse=simulate(self.m,z,t)
        self.assertFalse(np.array_equal(coarse.crossings,r.crossings))

    def test_benchmark_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=run_benchmark(tmp,n=4,steps=5,duration=1.)
            self.assertEqual(len(rows),5)
            for f in ("metrics.csv","run.json","trajectories.npz","benchmark.png"):
                self.assertGreater((Path(tmp)/f).stat().st_size,100)

if __name__ == "__main__":
    unittest.main()
