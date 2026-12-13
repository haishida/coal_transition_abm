import ast,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'source'))
from params import Params
from hys_core import settings,switch
class Test(unittest.TestCase):
    def test_conditions(self):
        for cond,values in [('HYS-01',[.01,.10,.05]),('HYS-02',[.07,.10,.08])]:
            for group,v in zip('ABC',values): self.assertEqual(settings(cond,group)[0]['ex_cost_Coal'],v)
    def test_switch(self):
        a,b=Params(),Params(); switch(a,b,.05); self.assertEqual((a.a_0,b.a_0,a.ex_cost_Coal,b.ex_cost_Coal),(.05,)*4)
    def test_noop(self):
        a,b=Params(),Params(); before=vars(a).copy(); switch(a,b,.01); self.assertEqual(vars(a),before)
    def test_invalid(self):
        for v in [float('nan'),float('inf'),0,.11]:
            a,b=Params(),Params(); before=vars(a).copy()
            with self.assertRaises(ValueError): switch(a,b,v)
            self.assertEqual(vars(a),before)
    def test_mismatch(self):
        a,b=Params(),Params(); b.a_0=.05
        with self.assertRaises(RuntimeError): switch(a,b,.08)
    def test_dynamic_function(self):
        tree=ast.parse((Path(__file__).parent/'source/agents.py').read_text()); node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='cost_of_mining'); p=Params(); ns={'params':p}; exec(compile(ast.Module(body=[node],type_ignores=[]),'agents.py','exec'),ns); f=ns['cost_of_mining']; self.assertEqual(f(10),.01); p.a_0=.08; self.assertEqual(f(10),.08); self.assertAlmostEqual(f(2,.03,.2,2),.83)
if __name__=='__main__': unittest.main(verbosity=2)
