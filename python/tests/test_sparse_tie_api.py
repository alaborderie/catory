"""One exact elastic triangle. No Blood process."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from catory import reinforced as r, _reinforced_pilot as pilot

def model(p,**opts):
    return p.CoupledTieModel(p.ElasticConcrete(1000,0),p.Steel(2000,500,10),1.2,
        "uniform_smeared_net",[(0,0),(1,0),(0,1)],[(0,1,2)],p.Rebar(.1,0,0,1,0),
        [(0,0),(0,1),(2,0)],[(1,0)],**opts)
def example(p,loads,sparse,shift=0):
    lines=['# reinforced coupled T3 concrete + embedded rebar tie: small strain, perfect bond',
           '# concrete elastic Ec_Pa 1000 nu 0','# steel Es_Pa 2000 fy_Pa 500 H_Pa 10',
           '# model thickness_m 1.2 formulation uniform_smeared_net nodes 3 elements 1 segments 1 bar_As_m2 0.1 bar_length_m 1',
           '# node_coord 0 0 0','# node_coord 1 1 0','# node_coord 2 0 1',
           '# element 0 0 1 2','# segment 0 0 1 2 0 0 1 0 0 1 0 0 1 0 1 -1 0 1 0 0 0']
    for name in ['concrete','steel','node','global']:
        lines.append('# '+name+'_columns '+' '.join(getattr(p,'_COUPLED_'+name.upper()+'_COLUMNS')))
    if sparse:lines.append('# solver sparse_elastic_direct: explicit opt-in elastic concrete + elastic steel sparse LDLt (factor_limit_bytes 67108864)')
    for k,t in enumerate(loads):
        lines.extend([f'concrete {k} 0 .5 1 .5 {t} 0 0 {1000*t} 0 0 0 0 1000 1000 {500*t*t} {250*t*t}',
                      f'steel {k} 0 1 {t} {2000*t} 500 0 0 2000 0 0 {1000*t*t} elastic {200*t} {100*t*t} 0'])
        for i,j in enumerate([-1,1,0]):
            lines.append(f'node {k} {i} {shift+(t if i==1 else 0)} 0 {j*500*t} 0 {j*200*t} 0 {j*700*t} 0')
        lines.append(f'global {k} {t} 2 1 0 0 0 0 700 {250*t*t} {100*t*t} {350*t*t} 0 0 0 0 0 0 {-700*t} {700*t} 0 0 .5 .1')
    return '\n'.join(lines)+'\n'


class SparseTieTests(unittest.TestCase):
    loads = (0., .01, -.02, 0.)

    def setUp(self):
        self.model = model(pilot)
        self.text = example(pilot, self.loads, True)

    def run_text(self, text, sparse=True):
        with patch.object(r, "_run_reinforced", return_value=text):
            return r.solve_coupled_tie(self.model, self.loads, sparse_elastic_direct=sparse)

    def test_exact_parity(self):
        dense = self.run_text(example(pilot, self.loads, False), False)
        with patch.object(pilot, "_dense_solve", side_effect=AssertionError):
            sparse = self.run_text(self.text)
        self.assertEqual(dense, sparse)
        self.assertEqual(sparse.steps[2].tangent_condensed, 700.)

    def test_prescribed_translation(self):
        for sparse in (True, False):
            with self.assertRaisesRegex(r.OutputError, "prescribed"):
                self.run_text(example(pilot, self.loads, sparse, .125), sparse)

    def test_explicit_option(self):
        option = "solver sparse_elastic_direct\n"
        self.assertNotIn(option, r.format_coupled_model(self.model, self.loads))
        self.assertIn(option, r.format_coupled_model(self.model, self.loads, sparse_elastic_direct=True))
        with patch.object(r, "_run_reinforced", side_effect=AssertionError):
            for m, loads, flag in (
                    (self.model, self.loads, 1),
                    (self.model, [0.], True),
                    (replace(self.model, experimental_line_search=True), self.loads, True),
                    (replace(self.model, concrete=r.MazarsConcrete(1000, 0, .001, .8, 1000)), self.loads, True)):
                with self.assertRaises(ValueError):
                    r.solve_coupled_tie(m, loads, sparse_elastic_direct=flag)

    def test_provenance(self):
        with self.assertRaises(r.OutputError):
            self.run_text(self.text, False)
        for text in (example(pilot, self.loads, False), self.text.replace("67108864", "0"),
                     self.text + "extra\n", self.text.rsplit("global", 1)[0]):
            with self.assertRaises(r.OutputError):
                self.run_text(text)

    def test_mutations(self):
        for prefix, field, value in [
            ('global 0 ',3,'2.0'),('global 0 ',9,'701'),('global 1 ',9,'701'),('global 1 ',4,'6'),('global 1 ',5,'1'),
            ('global 1 ',6,'1e-8'),('global 1 ',12,'0.5'),('global 1 ',20,'10'),
            ('node 1 1 ',3,'1.2'),('node 1 0 ',4,'1.2'),('steel 1 ',14,'10'),
            ('steel 1 ',13,'plastic'),('concrete 1 ',9,'20'),('global 1 ',16,'1e-7'),
            ('steel 1 ',9,'nan'),('node 1 2 ',9,'1e-6'),('global 1 ',23,'1')]:
            row = next(x for x in self.text.splitlines() if x.startswith(prefix))
            f = row.split()
            self.assertNotEqual(f[field], value)
            f[field] = value
            with self.subTest(prefix=prefix, field=field), self.assertRaises(r.OutputError):
                self.run_text(self.text.replace(row, " ".join(f)))


def affine_grid(n, t):
    """Unit square under axial extension, free transverse contraction."""
    stride = n+1
    nodes = [(i/n, j/n) for j in range(stride) for i in range(stride)]
    cells = []
    for j in range(n):
        for i in range(n):
            a = j*stride+i
            cells.extend([(a,a+1,a+stride+1), (a,a+stride+1,a+stride)])
    fixed = [(j*stride,0) for j in range(stride)]+[(0,1)]
    driven = [(j*stride+n,0) for j in range(stride)]
    m = r.CoupledTieModel(r.ElasticConcrete(1000,.2), r.Steel(2000,500,10), 1.2,
                         "uniform_smeared_net", nodes, cells, r.Rebar(.2,0,.5,1,.5),
                         fixed, driven)
    lines = example(pilot,[t],True).splitlines()
    out = [lines[0], '# concrete elastic Ec_Pa 1000 nu 0.2', lines[2],
           f'# model thickness_m 1.2 formulation uniform_smeared_net nodes {len(nodes)} elements {len(cells)} segments {n} bar_As_m2 0.2 bar_length_m 1']
    out.extend(f'# node_coord {i} {x} {y}' for i,(x,y) in enumerate(nodes))
    out.extend(f'# element {i} {a} {b} {c}' for i,(a,b,c) in enumerate(cells))
    for seg in pilot.partition_bar(nodes, cells, m.rebar):
        fields = [seg.index, *seg.nodes, *(v for i in seg.nodes for v in nodes[i]),
                  seg.px, seg.py, seg.qx, seg.qy, seg.length]
        for i in seg.nodes:
            x,y = nodes[i]
            fields.extend([(-n if x < (seg.px+seg.qx)/2 else n) if y == .5 else 0, 0])
        out.append('# segment '+' '.join(map(str,fields)))
    out.extend(lines[9:14])
    area = .5/n**2
    for i in range(len(cells)):
        out.append(f'concrete 0 {i} {area} 1 {area} {t} {-.2*t} 0 {1000*t} 0 0 0 0 1000 1000 {500*t*t} {area*500*t*t}')
    for i in range(n):
        out.append(f'steel 0 {i} {1/n} {t} {2000*t} 500 0 0 2000 0 0 {1000*t*t} elastic {400*t} {200*t*t/n} 0')
    for i,(x,y) in enumerate(nodes):
        sign = -1 if x == 0 else int(x == 1)
        fc = sign*1000*t/n*(.5 if y in (0,1) else 1)
        fs = sign*400*t if y == .5 else 0
        out.append(f'node 0 {i} {x*t} {-.2*y*t} {fc} 0 {fs} 0 {fc+fs} 0')
    free = 2*len(nodes)-len(fixed)-len(driven)
    out.append(f'global 0 {t} {free} 1 0 0 0 0 1400 {500*t*t} {200*t*t} {700*t*t} 0 0 0 0 0 0 {-1400*t} {1400*t} 0 0 1 .2')
    return m, '\n'.join(out)+'\n'


def neutral_bar(t):
    """T3, unit net thickness. Direction (1,-3) gives (t-9*t/9)/10."""
    import math
    length = math.hypot(.3, .9)
    area = .1/length
    m = replace(model(pilot), concrete=r.ElasticConcrete(1000,1/9),
                rebar=r.Rebar(area,0,.9,.3,0))
    lines = example(pilot,[t],True).splitlines()
    lines[1] = f'# concrete elastic Ec_Pa 1000 nu {1/9}'
    lines[3] = lines[3].split('bar_As_m2')[0]+f'bar_As_m2 {area} bar_length_m {length}'
    lines[8] = f'# segment 0 0 1 2 0 0 1 0 0 1 0 .9 .3 0 {length} .2 -.6 .1 -.3 -.3 .9'
    lines[14:] = [
        f'concrete 0 0 .5 1 .5 {t} {-t/9} 0 {1000*t} 0 0 0 0 1000 1000 {500*t*t} {250*t*t}',
        f'steel 0 0 {length} 0 0 500 0 0 2000 0 0 0 elastic 0 0 0',
        f'node 0 0 0 0 {-500*t} 0 0 0 {-500*t} 0',
        f'node 0 1 {t} 0 {500*t} 0 0 0 {500*t} 0',
        f'node 0 2 0 {-t/9} 0 0 0 0 0 0',
        f'global 0 {t} 2 1 0 0 0 0 500 {250*t*t} 0 {250*t*t} 0 0 0 0 0 0 {-500*t} {500*t} 0 0 .5 .1']
    return m, lines


class NeutralBarTests(unittest.TestCase):
    def solve(self, m, lines, t):
        with patch.object(r,'_run_reinforced',return_value='\n'.join(lines)+'\n'):
            return r.solve_coupled_tie(m,[t],sparse_elastic_direct=True)

    def test_exact_zero(self):
        for t in (.01,-.013,.0187):
            m, lines = neutral_bar(t)
            result = self.solve(m,lines,t)
            self.assertEqual(result.steps[0].tangent_condensed,500.)

    def test_false_steel_response(self):
        m, lines = neutral_bar(.01)
        for field, value, reason in [
                (4,'1e-14','strain'), (5,'1e-18','steel_stress'),
                (7,'1e-22','steel_plastic_strain'), (12,'1e-25','steel_energy'),
                (14,'1e-18','axial_force'), (15,'1e-25','segment_energy'),
                (16,'1e-25','segment_dissipation_step')]:
            edited = lines.copy()
            tokens = edited[15].split()
            tokens[field] = value
            edited[15] = ' '.join(tokens)
            with self.subTest(field=field), self.assertRaisesRegex(r.OutputError,'segment 0 '+reason):
                self.solve(m,edited,.01)

    def test_force_transfer_cannot_hide_in_total(self):
        m, lines = neutral_bar(.01)
        for i, sign in ((16,-1),(17,1)):
            tokens = lines[i].split()
            tokens[5] = str(sign*(5.-1e-8))
            tokens[7] = str(sign*1e-8)
            lines[i] = ' '.join(tokens)
        with self.assertRaisesRegex(r.OutputError,'steel force'):
            self.solve(m,lines,.01)


class WorkTests(unittest.TestCase):
    def test_spurious_small_global_reaction(self):
        # Absolute 1e-9 N is below the aggregate floor but too large for
        # the imposed small displacement and the reported elastic stiffness.
        t = 1e-5
        lines = example(pilot,[t],True).splitlines()
        tokens = lines[-1].split()
        tokens[20] = str(700*t+1e-9)
        lines[-1] = ' '.join(tokens)
        with patch.object(r,'_run_reinforced',return_value='\n'.join(lines)+'\n'), \
             self.assertRaisesRegex(r.OutputError,'reaction work'):
            r.solve_coupled_tie(model(pilot),[t],sparse_elastic_direct=True)

class ReactionTests(unittest.TestCase):
    def read(self, m, text, t):
        with patch.object(r, "_run_reinforced", return_value=text):
            return r.solve_coupled_tie(m,[t],sparse_elastic_direct=True)

    def test_self_balanced_transfer(self):
        # Three equally spaced nodes on one boundary. Sum, moment and work
        # of the force changes vanish, even on the displacement-driven edge.
        for t in (1e-12, -1e-12, 1e-6):
            m, text = affine_grid(4,t)
            self.read(m,text,t)
            for edge in (0,4):
                lines = text.splitlines()
                for j,weight in enumerate((1,-2,1)):
                    i = next(i for i,s in enumerate(lines) if s.startswith(f"node 0 {5*j+edge} "))
                    f = lines[i].split()
                    for k in (5,9):
                        f[k] = str(float(f[k])+weight*2e-9)
                    lines[i] = " ".join(f)
                with self.subTest(t=t,edge=edge), self.assertRaisesRegex(r.OutputError,"concrete force"):
                    self.read(m,"\n".join(lines)+"\n",t)

    def test_small_fixed_resultant(self):
        t = 1e-12
        m, text = affine_grid(4,t)
        lines = text.splitlines()
        for k in (19,21):
            f = lines[-1].split()
            f[k] = str(float(f[k])+2e-9)
            with self.subTest(k=k), self.assertRaisesRegex(r.OutputError,"reaction sum"):
                self.read(m,"\n".join(lines[:-1]+[" ".join(f)])+"\n",t)

    def test_unloaded_support(self):
        lines = example(pilot,[0.,.01],True).splitlines()
        fields = lines[16].split()
        self.assertEqual(fields[:3],["node","0","0"])
        fields[5] = fields[9] = "1e-12"
        lines[16] = " ".join(fields)
        with patch.object(r, "_run_reinforced", return_value="\n".join(lines)+"\n"), \
             self.assertRaisesRegex(r.OutputError,"concrete force"):
            r.solve_coupled_tie(model(pilot),[0.,.01],sparse_elastic_direct=True)

    def test_vertical_bar_and_rounding(self):
        import math
        m = replace(model(pilot), nodes=[(0,0),(0,1),(-1,0)],
                    rebar=r.Rebar(.1,0,0,0,1),
                    fixed=[(0,0),(0,1),(2,1)], driven=[(1,1)])
        for t in (1e-12, -.01, .02):
            rows = example(pilot,[t],True).splitlines()
            rows[5] = "# node_coord 1 0 1"
            rows[6] = "# node_coord 2 -1 0"
            rows[8] = "# segment 0 0 1 2 0 0 0 1 -1 0 0 0 0 1 1 0 -1 0 1 0 0"
            f = rows[14].split()
            f[6],f[7],f[9],f[10] = f[7],f[6],f[10],f[9]
            rows[14] = " ".join(f)
            for i in range(16,19):
                f = rows[i].split()
                for j in (3,5,7,9):
                    f[j],f[j+1] = f[j+1],f[j]
                rows[i] = " ".join(f)
            g = rows[-1].split()
            g[19:23] = ["0","0",str(math.nextafter(-700*t,0.)),str(700*t)]
            rows[-1] = " ".join(g)
            step, = self.read(m,"\n".join(rows)+"\n",t).steps
            self.assertEqual(step.reaction_driven_y,700*t)
            self.assertEqual(step.reaction_fixed_x,0.)
            g[21] = str(-700*t+abs(t)*1e-7)
            rows[-1] = " ".join(g)
            with self.assertRaisesRegex(r.OutputError,"reaction sum"):
                self.read(m,"\n".join(rows)+"\n",t)


class NetVolumeTests(unittest.TestCase):
    def test_refuse_before_process(self):
        for formulation in ("local_net_volume","uniform_smeared_net"):
            for cls in (r.CoupledTieModel,):
                # Gross .2 m minus .1 m² * 1 m / .5 m² is exactly zero.
                for t in (.2,.19):
                    m = cls(r.ElasticConcrete(1000,0),r.Steel(2000,500,10),t,
                            formulation,[(0,0),(1,0),(0,1)],[(0,1,2)],
                            r.Rebar(.1,0,0,1,0),[(0,0),(0,1),(2,0)],[(1,0)])
                    with self.subTest(formulation=formulation,cls=cls,t=t), \
                         patch.object(r,"_run_reinforced",side_effect=AssertionError), \
                         self.assertRaisesRegex(ValueError,"net concrete thickness"):
                        r.solve_coupled_tie(m,[.01],sparse_elastic_direct=True)

    def test_local_and_uniform(self):
        m,_ = affine_grid(4,.01)
        with self.assertRaisesRegex(ValueError,"net concrete thickness"):
            r.format_coupled_model(replace(m,formulation="local_net_volume"),
                                   [.01],sparse_elastic_direct=True)
        self.assertIn("uniform_smeared_net", r.format_coupled_model(
            m,[.01],sparse_elastic_direct=True))


class SparseFailures(unittest.TestCase):
    def invoke(self, script, timeout=2.0):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder, "fake")
            exe.write_text("#!/bin/sh\n" + script + "\n")
            exe.chmod(0o700)
            with patch.object(pilot, "_parse_coupled_output", side_effect=AssertionError):
                return r.solve_coupled_tie(model(pilot), [.01], binary=exe,
                                           timeout=timeout, sparse_elastic_direct=True)

    def test_factor_limit(self):
        message = "factor 67108865 bytes, exceeding limit 67108864 bytes"
        with self.assertRaisesRegex(r.SolveFailed, "exceeding limit") as exc:
            self.invoke(f"echo '{message}' >&2; exit 1")
        self.assertEqual(exc.exception.returncode, 1)
        self.assertIn(message, exc.exception.stderr)

    def test_model_rejected(self):
        with self.assertRaises(r.InputRejected) as exc:
            self.invoke("echo 'invalid model' >&2; exit 2")
        self.assertEqual(exc.exception.returncode, 2)

    def test_timeout(self):
        with self.assertRaises(r.SolveFailed) as exc:
            self.invoke("exec sleep 2", .05)
        self.assertIsNone(exc.exception.returncode)

    def test_bad_output(self):
        for body in ("exit 0", "printf truncated", "echo invalid", "echo warning >&2; echo done"):
            with self.subTest(body=body), self.assertRaises(r.OutputError):
                self.invoke(body)

    def test_directive_only(self):
        m = model(pilot)
        values = (0., .01, 0.)
        dense = pilot.format_coupled_model(m, values)
        sparse = r.format_coupled_model(m, iter(values), sparse_elastic_direct=True)
        self.assertEqual(sparse.count("solver sparse_elastic_direct\n"), 1)
        self.assertEqual(sparse.replace("solver sparse_elastic_direct\n", ""), dense)

class ShearCycle(unittest.TestCase):
    def test_shear_poisson_and_return(self):
        # ux = t*x, uy = t*(x - nu*y), nu=1/4. Net volume .5.
        # sigma_x=1000t, sigma_y=0, shear=400t, axial steel force=200t.
        values = (0., .01, -.02, 0.)
        m = replace(model(pilot), concrete=r.ElasticConcrete(1000,.25),
                    driven=[(1,0),(1,1)])
        lines = example(pilot, values, True).splitlines()[:14]
        lines[1] = "# concrete elastic Ec_Pa 1000 nu 0.25"
        for k,t in enumerate(values):
            lines.extend([
                f"concrete {k} 0 .5 1 .5 {t} {-t/4} {t} {1000*t} 0 {400*t} 0 0 1000 1000 {700*t*t} {350*t*t}",
                f"steel {k} 0 1 {t} {2000*t} 500 0 0 2000 0 0 {1000*t*t} elastic {200*t} {100*t*t} 0",
                f"node {k} 0 0 0 {-700*t} {-200*t} {-200*t} 0 {-900*t} {-200*t}",
                f"node {k} 1 {t} {t} {500*t} {200*t} {200*t} 0 {700*t} {200*t}",
                f"node {k} 2 0 {-t/4} {200*t} 0 0 0 {200*t} 0",
                f"global {k} {t} 1 1 0 0 0 0 900 {350*t*t} {100*t*t} {450*t*t} 0 0 0 0 0 0 {-700*t} {700*t} {-200*t} {200*t} .5 .1"])
        text = "\n".join(lines)+"\n"
        for sparse in (True, False):
            data = text if sparse else text.replace(lines[13]+"\n","")
            with patch.object(r, "_run_reinforced", return_value=data):
                result = r.solve_coupled_tie(m,values,sparse_elastic_direct=sparse)
                for step in result.steps:
                    self.assertAlmostEqual(step.tangent_condensed,900.)
            if sparse:
                for row,column in ((20,8),(20,11),(23,4),(25,22),(25,12),(25,9)):
                    bad = lines.copy()
                    fields = bad[row].split()
                    fields[column] = str(float(fields[column])+.001)
                    bad[row] = " ".join(fields)
                    with self.subTest(row=row,column=column), \
                         patch.object(r,"_run_reinforced",return_value="\n".join(bad)+"\n"), \
                         self.assertRaises(r.OutputError):
                        r.solve_coupled_tie(m,values,sparse_elastic_direct=True)

    def test_residual_not_a_free_budget(self):
        rows = example(pilot, [.01], True).splitlines()
        fields = rows[-1].split()
        # Under 7e-12 N, but all nodal forces in the free directions are zero.
        fields[6] = fields[8] = "5e-12"
        rows[-1] = " ".join(fields)
        with patch.object(r,"_run_reinforced",return_value="\n".join(rows)+"\n"), \
             self.assertRaisesRegex(r.OutputError,"reported residual"):
            r.solve_coupled_tie(model(pilot),[.01],sparse_elastic_direct=True)


class SparseReaderBoundaryTests(unittest.TestCase):
    """Synthetic boundary cases for the elastic sparse output reader."""

    def read(self, m, loads, text):
        with patch.object(r, "_run_reinforced", return_value=text) as run, \
             patch.object(pilot, "_parse_coupled_output",
                          side_effect=AssertionError("dense fallback")), \
             patch.object(pilot, "_dense_solve",
                          side_effect=AssertionError("dense solve")):
            result = r.solve_coupled_tie(
                m, loads, sparse_elastic_direct=True)
        run.assert_called_once()
        return result

    def edited(self, text, prefix, changes):
        lines = text.splitlines()
        matches = [i for i, row in enumerate(lines)
                   if row.startswith(prefix)]
        self.assertEqual(len(matches), 1, prefix)
        i = matches[0]
        fields = lines[i].split()
        before = fields.copy()
        for index, value in changes.items():
            fields[index] = str(value)
        self.assertNotEqual(fields, before)
        lines[i] = " ".join(fields)
        return "\n".join(lines) + "\n"

    def test_tiny_signed_loads_relative_checks(self):
        for t in (2.0**-40, -2.0**-40, 2.0**-80):
            m = model(pilot)
            text = example(pilot, [t], True)
            with self.subTest(t=t):
                step, = self.read(m, [t], text).steps
                self.assertEqual(step.tangent_condensed, 700.0)

            cases = (
                ("concrete 0 0 ", 6, t, "triangle 0 exx"),
                ("concrete 0 0 ", 9, 1000*t, "triangle 0 sxx"),
                ("concrete 0 0 ", 16, 500*t*t,
                 "triangle 0 energy_density"),
                ("concrete 0 0 ", 17, 250*t*t,
                 "triangle 0 stored_energy"),
                ("steel 0 0 ", 4, t, "segment 0 strain"),
                ("steel 0 0 ", 5, 2000*t, "segment 0 steel_stress"),
                ("steel 0 0 ", 12, 1000*t*t,
                 "segment 0 steel_energy"),
                ("steel 0 0 ", 14, 200*t, "segment 0 axial_force"),
                ("steel 0 0 ", 15, 100*t*t,
                 "segment 0 segment_energy"),
                ("global 0 ", 10, 250*t*t, "global balance"),
                ("global 0 ", 11, 100*t*t, "global balance"),
                ("global 0 ", 12, 350*t*t, "global balance"),
            )
            for prefix, field, value, reason in cases:
                bad = self.edited(text, prefix, {
                    field: value*(1.0 + 1e-6),
                })
                with self.subTest(t=t, prefix=prefix, field=field), \
                     self.assertRaisesRegex(r.OutputError, reason):
                    self.read(m, [t], bad)

    def test_tiny_load_reaction_work_and_reaction_sum(self):
        t = 2.0**-60
        m = model(pilot)
        text = example(pilot, [t], True)
        self.read(m, [t], text)

        # Both errors are far below 1e-8 N.
        bad = self.edited(text, "global 0 ", {
            20: 700*t*(1.0 + 1e-6),
        })
        with self.assertRaisesRegex(r.OutputError, "reaction work"):
            self.read(m, [t], bad)

        bad = self.edited(text, "global 0 ", {
            19: -700*t*(1.0 + 1e-10),
        })
        with self.assertRaisesRegex(r.OutputError, "reaction sum"):
            self.read(m, [t], bad)

    def test_concrete_rounding_boundary(self):
        # The unit triangle has magnitude |t| for this displacement.
        t = 2.0**-10
        m = model(pilot)
        text = example(pilot, [t], True)
        de = 16*math.ulp(t)
        ds = 1000*de

        # Mutate a zero strain component independently. Its local
        # comparison has a rounding allowance, unlike stored energy.
        near = self.edited(text, "concrete 0 0 ", {7: de/2})
        self.read(m, [t], near)

        far = self.edited(text, "concrete 0 0 ", {7: 2*de})
        with self.assertRaisesRegex(r.OutputError, "triangle 0 eyy"):
            self.read(m, [t], far)

        far = self.edited(text, "concrete 0 0 ", {10: 2*ds})
        with self.assertRaisesRegex(r.OutputError, "triangle 0 syy"):
            self.read(m, [t], far)

    def test_quasi_rigid_triangle_rounding_noise_energy(self):
        # M1: a rigidly translated triangle (analytical strain = 0) with
        # rounding-noise printed strain de/2 has consistent nonzero energy.
        t = 2.0**-7
        m = replace(
            model(pilot),
            thickness=1.1,
            nodes=[(0, 0), (1, 0), (0, 1), (2, 0), (1, 1)],
            triangles=[(0, 1, 2), (1, 3, 4)],
        )
        de = 16*math.ulp(4*t)
        exx = de/2
        sxx = 1000*exx
        density = 500*exx*exx
        stored = 250*exx*exx
        fc_noise = 500*exx
        ec = 250*t*t + stored
        es = 100*t*t
        rows = example(pilot, [t], True).splitlines()
        head = rows[:3] + [
            "# model thickness_m 1.1 formulation uniform_smeared_net "
            "nodes 5 elements 2 segments 1 bar_As_m2 0.1 bar_length_m 1",
        ]
        head.extend(rows[4:7])
        head.extend([
            "# node_coord 3 2 0",
            "# node_coord 4 1 1",
            "# element 0 0 1 2",
            "# element 1 1 3 4",
        ])
        head.extend(rows[8:14])
        head.extend([
            rows[14],
            f"concrete 0 1 .5 1 .5 {exx} 0 0 {sxx} 0 0 "
            f"0 0 1000 1000 {density} {stored}",
            rows[15],
            rows[16],
            f"node 0 1 {t} 0 {500*t-fc_noise} 0 {200*t} 0 "
            f"{700*t-fc_noise} 0",
            rows[18],
            f"node 0 3 {t} 0 {fc_noise} 0 0 0 {fc_noise} 0",
            f"node 0 4 {t} 0 0 0 0 0 0 0",
            f"global 0 {t} 6 1 0 {fc_noise} {fc_noise} 0 "
            f"700 {ec} {es} {ec+es} 0 0 0 0 0 0 "
            f"{-700*t} {700*t-fc_noise} 0 0 1 .1",
        ])
        text = "\n".join(head) + "\n"
        self.read(m, [t], text)
        bad = self.edited(text, "concrete 0 1 ", {16: 2*density})
        with self.assertRaisesRegex(r.OutputError, "triangle 1 energy_density"):
            self.read(m, [t], bad)

    def test_large_cancelling_fixed_reaction_scale(self):
        # M2: pure shear with large cancelling fixed_x reactions (+-5e8 N,
        # sum = 0, magnitude = 1e9 N). 1e-7 N cancellation noise exceeds
        # 1e-8 * 1 N but is within 1e-12 * 1e9 N; larger error is rejected.
        t = 0.01
        E = 2e11
        Es = 2e11
        m = replace(
            model(pilot),
            concrete=r.ElasticConcrete(E, 0.0),
            steel=r.Steel(Es, 5e10, 1e9),
            fixed=[(0, 0), (0, 1), (1, 0), (2, 0)],
            driven=[(1, 1)],
        )
        sxy = 0.5*E*t
        f = 0.25*E*t
        density = 0.5*sxy*t
        ec = 0.5*density
        stiffness = 0.25*E
        rows = example(pilot, [t], True).splitlines()[:14]
        rows[1] = f"# concrete elastic Ec_Pa {E} nu 0"
        rows[2] = f"# steel Es_Pa {Es} fy_Pa 5e10 H_Pa 1e9"
        rows.extend([
            f"concrete 0 0 .5 1 .5 0 0 {t} 0 0 {sxy} 0 0 {E} {E} {density} {ec}",
            f"steel 0 0 1 0 0 5e10 0 0 {Es} 0 0 0 elastic 0 0 0",
            f"node 0 0 0 0 {-f} {-f} 0 0 {-f} {-f}",
            f"node 0 1 0 {t} 0 {f} 0 0 0 {f}",
            f"node 0 2 0 0 {f} 0 0 0 {f} 0",
            f"global 0 {t} 1 1 0 0 0 0 {stiffness} {ec} 0 {ec} 0 0 0 0 0 0 0 0 {-f} {f} .5 .1",
        ])
        text = "\n".join(rows) + "\n"
        self.read(m, [t], text)
        noisy = self.edited(text, "global 0 ", {19: 1e-7})
        self.read(m, [t], noisy)
        bad = self.edited(text, "global 0 ", {19: 2e-3})
        with self.assertRaisesRegex(r.OutputError, "reaction sum"):
            self.read(m, [t], bad)

    def weak_triangle(self, t, h):
        # A second triangle lies to the left of the original triangle.
        # Its x strain is h, independently of the first triangle's t.
        # Its free x residual is 500*abs(h).
        base = model(pilot)
        m = replace(
            base, thickness=1.1,
            nodes=[(0, 0), (1, 0), (0, 1), (-1, 0)],
            triangles=[(0, 1, 2), (0, 2, 3)],
        )
        rows = example(pilot, [t], True).splitlines()
        head = rows[:3] + [
            "# model thickness_m 1.1 formulation uniform_smeared_net "
            "nodes 4 elements 2 segments 1 bar_As_m2 0.1 bar_length_m 1",
        ]
        head.extend(rows[4:7])
        head.extend([
            "# node_coord 3 -1 0",
            "# element 0 0 1 2",
            "# element 1 0 2 3",
        ])
        head.extend(rows[8:14])
        ec = 250*t*t + 250*h*h
        es = 100*t*t
        residual = abs(500*h)
        head.extend([
            rows[14],
            f"concrete 0 1 .5 1 .5 {h} 0 0 {1000*h} 0 0 "
            f"0 0 1000 1000 {500*h*h} {250*h*h}",
            rows[15],
            f"node 0 0 0 0 {-500*t+500*h} 0 {-200*t} 0 "
            f"{-700*t+500*h} 0",
            rows[17],
            rows[18],
            f"node 0 3 {-h} 0 {-500*h} 0 0 0 {-500*h} 0",
            f"global 0 {t} 4 1 0 {residual} {residual} 0 "
            f"700 {ec} {es} {ec+es} 0 0 0 0 0 0 "
            f"{-700*t+500*h} {700*t} 0 0 1 .1",
        ])
        return m, "\n".join(head) + "\n"

    def test_weak_triangle_beside_loaded_triangle(self):
        t = 2.0**-7
        for h in (2.0**-50, -2.0**-50, 0.0):
            m, text = self.weak_triangle(t, h)
            with self.subTest(h=h):
                self.read(m, [t], text)

            for field, value, reason in (
                (6, h, "exx"),
                (9, 1000*h, "sxx"),
                (16, 500*h*h, "energy_density"),
                (17, 250*h*h, "stored_energy"),
            ):
                changed = value*1.001 if value else 1e-30
                bad = self.edited(text, "concrete 0 1 ", {
                    field: changed,
                })
                with self.subTest(h=h, field=field), \
                     self.assertRaisesRegex(
                         r.OutputError, "triangle 1 " + reason):
                    self.read(m, [t], bad)

    def single_steel_contribution(self):
        # A weak Poisson contraction loads one horizontal steel segment.
        # Node 1 x is free. Its steel and concrete forces cancel exactly.
        nu = 2.0**-40
        t = 7.0/1024
        x = -5*nu/1024
        m = replace(
            model(pilot),
            concrete=r.ElasticConcrete(1000, nu),
            driven=[(2, 1)],
        )
        rows = example(pilot, [t], True).splitlines()[:14]
        rows[1] = f"# concrete elastic Ec_Pa 1000 nu {nu}"
        sx = -400*x
        sy = 1000*t
        fc = sx/2
        fs = 200*x
        fy = sy/2
        energy = (sx*x + sy*t)/2
        ec = energy/2
        es = 100*x*x
        rows.extend([
            f"concrete 0 0 .5 1 .5 {x} {t} 0 {sx} {sy} 0 "
            f"0 0 1000 1000 {energy} {ec}",
            f"steel 0 0 1 {x} {2000*x} 500 0 0 2000 0 0 "
            f"{1000*x*x} elastic {fs} {es} 0",
            f"node 0 0 0 0 {-fc} {-fy} {-fs} 0 0 {-fy}",
            f"node 0 1 {x} 0 {fc} 0 {fs} 0 0 0",
            f"node 0 2 0 {t} 0 {fy} 0 0 0 {fy}",
            f"global 0 {t} 2 1 0 0 0 0 500 {ec} {es} "
            f"{ec+es} 0 0 0 0 0 0 0 0 {-fy} {fy} .5 .1",
        ])
        return m, t, x, "\n".join(rows) + "\n"

    def test_weak_nonzero_segment(self):
        m, t, x, text = self.single_steel_contribution()
        self.assertNotEqual(x, 0.0)
        self.assertLess(abs(x/t), 1e-11)
        self.read(m, [t], text)

        for field, value, reason in (
            (4, x, "strain"),
            (5, 2000*x, "steel_stress"),
            (12, 1000*x*x, "steel_energy"),
            (14, 200*x, "axial_force"),
            (15, 100*x*x, "segment_energy"),
        ):
            bad = self.edited(text, "steel 0 0 ", {
                field: value*1.001,
            })
            with self.subTest(field=field), \
                 self.assertRaisesRegex(
                     r.OutputError, "segment 0 " + reason):
                self.read(m, [t], bad)

    def prescribed_peak(self, t, residual):
        # nu=0, ux=t*x, uy=t*x+q*y. Only node 2 y is free.
        # The largest prescribed component is node 0 x (-950*t).
        # The largest driven component is only 700*t.
        m = replace(model(pilot), driven=[(1, 0), (1, 1)])
        q = residual/500
        rows = example(pilot, [t], True).splitlines()[:14]
        density = 750*t*t + 500*q*q
        ec = density/2
        es = 100*t*t
        rows.extend([
            f"concrete 0 0 .5 1 .5 {t} {q} {t} "
            f"{1000*t} {1000*q} {500*t} 0 0 1000 1000 "
            f"{density} {ec}",
            f"steel 0 0 1 {t} {2000*t} 500 0 0 2000 0 0 "
            f"{1000*t*t} elastic {200*t} {es} 0",
            f"node 0 0 0 0 {-750*t} {-250*t-residual} "
            f"{-200*t} 0 {-950*t} {-250*t-residual}",
            f"node 0 1 {t} {t} {500*t} {250*t} "
            f"{200*t} 0 {700*t} {250*t}",
            f"node 0 2 0 {q} {250*t} {residual} 0 0 "
            f"{250*t} {residual}",
            f"global 0 {t} 1 1 0 {residual} 0 {residual} "
            f"950 {ec} {es} {ec+es} 0 0 0 0 0 0 "
            f"{-700*t} {700*t} {-250*t-residual} {250*t} .5 .1",
        ])
        return m, "\n".join(rows) + "\n"

    def test_prescribed_scale_floor_and_fixed_peak(self):
        for t in (2.0**-12, 2.0**-6, -2.0**-6):
            scale = max(1.0, 950*abs(t))
            limit = 1e-12*scale
            self.assertGreater(limit, 1e-12*700*abs(t))

            for residual in (math.nextafter(limit, 0.0), limit):
                m, text = self.prescribed_peak(t, residual)
                with self.subTest(t=t, residual=residual):
                    step, = self.read(m, [t], text).steps
                    self.assertEqual(step.residual_max, residual)
                    self.assertEqual(step.residual_y, residual)

            above = math.nextafter(limit, math.inf)
            m, text = self.prescribed_peak(t, above)
            with self.subTest(t=t, residual=above), \
                 self.assertRaisesRegex(r.OutputError, "^residual$"):
                self.read(m, [t], text)

    def test_invalid_residual_components(self):
        t = 2.0**-6
        m, text = self.prescribed_peak(t, 2e-12)
        self.read(m, [t], text)

        for changes in (
            {6: 3e-12},
            {6: 1e-12},
            {7: -1e-15},
            {8: -2e-12},
        ):
            bad = self.edited(text, "global 0 ", changes)
            with self.subTest(changes=changes), \
                 self.assertRaisesRegex(r.OutputError, "^residual$"):
                self.read(m, [t], bad)

    def test_two_steel_contributions_both_bounds(self):
        t = 1.0/128
        m, text = affine_grid(2, t)
        self.read(m, [t], text)

        # Central node 4 has two opposite horizontal contributions.
        # Their absolute sum is exactly 6.25 N.
        variation = 2*400*t
        slack = 12*math.ulp(variation)
        total = 64*math.ulp(variation)
        lo = total - slack
        hi = total + slack
        self.assertGreater(lo, 0.0)
        self.assertLess(hi, 1e-12)

        # Exercise the grouping envelope independently of the global
        # convergence threshold. The perturbation is within the local
        # tolerance on the assembled steel subtotal.
        shifted = self.edited(text, "node 0 4 ", {
            7: total,
            9: total,
        })
        for residual in (lo, total, hi):
            data = self.edited(shifted, "global 0 ", {
                6: residual,
                7: residual,
            })
            with self.subTest(residual=residual):
                step, = self.read(m, [t], data).steps
                self.assertEqual(step.residual_x, residual)

        for residual in (math.nextafter(lo, 0.0),
                         math.nextafter(hi, math.inf)):
            data = self.edited(shifted, "global 0 ", {
                6: residual,
                7: residual,
            })
            with self.subTest(residual=residual), \
                 self.assertRaisesRegex(
                     r.OutputError, "reported residual"):
                self.read(m, [t], data)

    def test_grouping_slack_is_axis_local(self):
        t = 1.0/128
        m, text = affine_grid(2, t)
        residual = math.ulp(800*t)
        bad = self.edited(text, "global 0 ", {
            6: residual,
            8: residual,
        })
        with self.assertRaisesRegex(r.OutputError, "reported residual"):
            self.read(m, [t], bad)

    def test_single_nonzero_steel_contribution_is_exact(self):
        m, t, x, text = self.single_steel_contribution()
        self.read(m, [t], text)
        residual = math.ulp(abs(200*x))
        self.assertGreater(residual, 0.0)
        bad = self.edited(text, "global 0 ", {
            6: residual,
            7: residual,
        })
        with self.assertRaisesRegex(r.OutputError, "reported residual"):
            self.read(m, [t], bad)

    def test_no_steel_contribution_is_exact(self):
        t = 2.0**-6
        residual = 2e-12
        m, text = self.prescribed_peak(t, residual)
        self.read(m, [t], text)
        for changed in (math.nextafter(residual, 0.0),
                        math.nextafter(residual, math.inf)):
            bad = self.edited(text, "global 0 ", {
                6: changed,
                8: changed,
            })
            with self.subTest(changed=changed), \
                 self.assertRaisesRegex(
                     r.OutputError, "reported residual"):
                self.read(m, [t], bad)

    def test_reaction_sum_all_groups_and_axes(self):
        t = 2.0**-6
        m, text = self.prescribed_peak(t, 0.0)
        self.read(m, [t], text)
        expected = (-700*t, 700*t, -250*t, 250*t)
        for field, value in enumerate(expected, start=19):
            near = self.edited(text, "global 0 ", {
                field: math.nextafter(value, 0.0),
            })
            with self.subTest(field=field, rounding=True):
                self.read(m, [t], near)

            bad = self.edited(text, "global 0 ", {
                field: value*(1.0 + 1e-10),
            })
            with self.subTest(field=field, rounding=False), \
                 self.assertRaisesRegex(r.OutputError, "reaction sum"):
                self.read(m, [t], bad)

    def test_return_to_zero_rejects_rigid_translation(self):
        loads = (0.01, 0.0)
        m = model(pilot)
        text = example(pilot, loads, True)
        self.read(m, loads, text)

        # Equal translations preserve every strain, stress and energy.
        for axis in (3, 4):
            bad = text
            for node in range(3):
                bad = self.edited(bad, f"node 1 {node} ", {
                    axis: 0.125,
                })
            with self.subTest(axis=axis), \
                 self.assertRaisesRegex(
                     r.OutputError,
                     "nonzero displacement at prescribed zero load"):
                self.read(m, loads, bad)

    def test_iteration_limits_and_predictor(self):
        t = 0.01
        m = model(pilot)
        text = example(pilot, [t], True)
        self.read(m, [t], text)

        valid = self.edited(text, "global 0 ", {4: 5})
        step, = self.read(m, [t], valid).steps
        self.assertEqual(step.newton_iterations, 5)
        self.assertFalse(step.predictor_used)

        for field, value in ((3, 1), (4, 0), (4, 6), (5, 1)):
            bad = self.edited(text, "global 0 ", {field: value})
            with self.subTest(field=field, value=value), \
                 self.assertRaisesRegex(
                     r.OutputError, "sparse iteration data"):
                self.read(m, [t], bad)

        for field, value in ((3, "2.0"), (4, "+1"),
                             (4, "1e0"), (5, "-0"),
                             (4, "\u0661")):
            bad = self.edited(text, "global 0 ", {field: value})
            with self.subTest(field=field, value=value), \
                 self.assertRaisesRegex(
                     r.OutputError, "sparse step counters"):
                self.read(m, [t], bad)

    def test_sparse_header_exact_and_unique(self):
        t = 0.01
        m = model(pilot)
        text = example(pilot, [t], True)
        header, = [row for row in text.splitlines()
                   if row.startswith("# solver ")]
        for changed in (
            header.replace("67108864", "67108863"),
            header.replace("67108864", "67108865"),
            header.replace("sparse_elastic_direct", "dense"),
            header + " ",
        ):
            bad = text.replace(header, changed, 1)
            with self.subTest(header=changed), \
                 self.assertRaisesRegex(r.OutputError, "sparse provenance"):
                self.read(m, [t], bad)

        duplicate = text.replace(header, header + "\n" + header, 1)
        with self.assertRaisesRegex(r.OutputError, "invalid concrete row"):
            self.read(m, [t], duplicate)

    def test_dense_request_never_imports_sparse_reader(self):
        import builtins

        original_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None,
                           fromlist=(), level=0):
            if (name == "_sparse_tie"
                    or name.endswith("._sparse_tie")
                    or "_sparse_tie" in (fromlist or ())):
                raise AssertionError("sparse reader imported in dense mode")
            return original_import(name, globals, locals, fromlist, level)

        m = model(pilot)
        loads = (0.01,)
        text = example(pilot, loads, False)
        with patch.object(builtins, "__import__", guarded_import), \
             patch.object(r, "_run_reinforced", return_value=text):
            self.assertEqual(
                r.format_coupled_model(m, loads),
                pilot.format_coupled_model(m, loads),
            )
            result = r.solve_coupled_tie(m, loads)
        self.assertEqual(result.steps[0].tangent_condensed, 700.0)
