"""
test_simplex.py — Tests unitaires pour l'algorithme du simplexe.

Exécuter :
    python -m pytest tests/test_simplex.py -v
    # ou
    python tests/test_simplex.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import unittest
from simplex import solve


class TestSimplex(unittest.TestCase):

    def _check_optimal(self, result, expected_obj, expected_sol=None, tol=1e-4):
        self.assertEqual(result.status, "optimal", msg=result.message)
        self.assertAlmostEqual(result.objective_value, expected_obj, delta=tol,
                               msg=f"Valeur objectif attendue {expected_obj}, obtenue {result.objective_value}")
        if expected_sol is not None:
            for i, (got, exp) in enumerate(zip(result.solution, expected_sol)):
                self.assertAlmostEqual(got, exp, delta=tol,
                                       msg=f"x{i+1}: attendu {exp}, obtenu {got}")

    # ── Test 1 : Problème simple (max) ────────────────────────────
    def test_simple_max(self):
        # max 3x1+2x2 s.t. x1+2x2<=14, 2x1+x2<=14, x1<=6, x2<=6
        # Optimum : x1=x2=14/3 ≈ 4.667, z = 70/3 ≈ 23.333
        c = [3, 2]
        A = [[1, 2], [2, 1], [1, 0], [0, 1]]
        b = [14, 14, 6, 6]
        signs = ["<=", "<=", "<=", "<="]
        result = solve(np.array(c), np.array(A), np.array(b), signs, "max")
        self._check_optimal(result, 70/3)

    # ── Test 2 : Fabrication ceintures ────────────────────────────
    def test_belt_manufacturing(self):
        # max 2x1+1.5x2, solution : x1=200, x2=600, z=1300
        c = [2, 1.5]
        A = [[2, 1], [1, 1], [1, 0], [0, 1]]
        b = [1000, 800, 400, 700]
        signs = ["<=", "<=", "<=", "<="]
        result = solve(np.array(c), np.array(A), np.array(b), signs, "max")
        self.assertEqual(result.status, "optimal")
        self.assertAlmostEqual(result.objective_value, 1300.0, delta=0.01)

    # ── Test 3 : Minimisation ─────────────────────────────────────
    def test_min_equality(self):
        c = [1, 6, 1, 5]
        A = [[5, -4, 13, -2], [1, -1, 5, -1]]
        b = [20, 8]
        signs = ["=", "="]
        result = solve(np.array(c), np.array(A), np.array(b), signs, "min")
        self.assertEqual(result.status, "optimal")
        # Toutes les variables doivent être ≥ 0
        self.assertTrue(all(x >= -1e-8 for x in result.solution),
                        msg=f"Solution négative : {result.solution}")

    # ── Test 4 : Contraintes mixtes ───────────────────────────────
    def test_mixed_constraints(self):
        c = [5, 4, 3]
        A = [[6, 4, 2], [3, 2, 5], [5, 6, 5]]
        b = [240, 270, 420]
        signs = ["<=", "<=", "<="]
        result = solve(np.array(c), np.array(A), np.array(b), signs, "max")
        self.assertEqual(result.status, "optimal")
        self.assertTrue(result.objective_value > 0)

    # ── Test 5 : Solution nulle ───────────────────────────────────
    def test_zero_solution(self):
        c = [1, 2]
        A = [[1, 0], [0, 1]]
        b = [0, 0]
        signs = ["<=", "<="]
        result = solve(np.array(c, dtype=float),
                       np.array(A, dtype=float),
                       np.array(b, dtype=float),
                       signs, "max")
        self.assertEqual(result.status, "optimal")
        self.assertAlmostEqual(result.objective_value, 0.0, delta=1e-8)

    # ── Test 6 : Résultat correct Phase I → Phase II ──────────────
    def test_phase_transition(self):
        """Vérifie que la base Phase I est bien passée à Phase II."""
        c = [2, 1.5]
        A = [[2, 1], [1, 1]]
        b = [100, 80]
        signs = ["<=", "<="]
        result = solve(np.array(c), np.array(A), np.array(b), signs, "max")
        self.assertEqual(result.status, "optimal")
        p2_iters = [it for it in result.iterations if it.phase == 2]
        self.assertTrue(len(p2_iters) >= 1, "Aucune itération Phase II trouvée")

    # ── Test 7 : Infaisable ───────────────────────────────────────
    def test_infeasible(self):
        """x1 + x2 = 10 et x1 + x2 = 5 → infaisable."""
        c = [1, 1]
        A = [[1, 1], [1, 1]]
        b = [10, 5]
        signs = ["=", "="]
        result = solve(np.array(c, dtype=float),
                       np.array(A, dtype=float),
                       np.array(b, dtype=float),
                       signs, "max")
        self.assertEqual(result.status, "infeasible")


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestSimplex)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
