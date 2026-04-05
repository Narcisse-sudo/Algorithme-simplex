"""
core.py — Algorithme du Simplexe (Phase I & II)
Implémentation fidèle à la méthode du tableau vue en cours.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


# ─────────────────────────────────────────────
# Structures de données
# ─────────────────────────────────────────────

@dataclass
class SimplexIteration:
    """Représente un tableau du simplexe à une itération donnée."""
    iteration: int
    phase: int
    tableau: np.ndarray          # Tableau complet (m+1) x (n+1)
    base: List[int]              # Indices des variables de base
    entering: Optional[int] = None   # Variable entrante (indice)
    leaving: Optional[int] = None    # Variable sortante (indice)
    objective_value: float = 0.0


@dataclass
class SimplexResult:
    """Résultat complet de la résolution."""
    status: str                          # 'optimal', 'unbounded', 'infeasible'
    solution: Optional[np.ndarray] = None
    objective_value: Optional[float] = None
    n_original: int = 0
    iterations: List[SimplexIteration] = field(default_factory=list)
    message: str = ""


# ─────────────────────────────────────────────
# Construction du système augmenté (Phase I)
# ─────────────────────────────────────────────

def build_phase1_system(c: np.ndarray,
                        A: np.ndarray,
                        b: np.ndarray,
                        signs: List[str]):
    """
    Construit le système augmenté pour la Phase I.

    Pour chaque contrainte :
      <=  → variable d'écart (slack) +s_i
      >=  → variable d'excès -e_i  + variable artificielle +a_i
      =   → variable artificielle +a_i

    Renvoie :
      c_phase1   : vecteur de coût Phase I (minimiser somme des artificielles)
      A_ext      : matrice augmentée
      base       : indices de la base initiale
      art_vars   : indices des variables artificielles
    """
    m, n = A.shape
    rows = []
    base = []
    art_vars = []

    # On numérote les colonnes ajoutées après les n variables originales
    n_slack = 0
    n_excess = 0
    n_art = 0
    col = n  # prochain indice disponible

    col_slack = []   # colonnes des slacks
    col_excess = []  # colonnes des excès
    col_art = []     # colonnes des artificielles

    for i, sign in enumerate(signs):
        if sign == "<=":
            col_slack.append(col)
            col += 1
            n_slack += 1
        elif sign == ">=":
            col_excess.append(col)
            col += 1
            col_art.append(col)
            col += 1
            n_excess += 1
            n_art += 1
        elif sign == "=":
            col_art.append(col)
            col += 1
            n_art += 1

    total_cols = col  # nombre total de colonnes (hors colonne b)
    A_ext = np.zeros((m, total_cols))
    A_ext[:, :n] = A

    slack_idx = 0
    excess_idx = 0
    art_idx = 0

    for i, sign in enumerate(signs):
        if sign == "<=":
            A_ext[i, col_slack[slack_idx]] = 1.0
            base.append(col_slack[slack_idx])
            slack_idx += 1
        elif sign == ">=":
            A_ext[i, col_excess[excess_idx]] = -1.0
            A_ext[i, col_art[art_idx]] = 1.0
            base.append(col_art[art_idx])
            art_vars.append(col_art[art_idx])
            excess_idx += 1
            art_idx += 1
        elif sign == "=":
            A_ext[i, col_art[art_idx]] = 1.0
            base.append(col_art[art_idx])
            art_vars.append(col_art[art_idx])
            art_idx += 1

    # Coût Phase I : minimiser la somme des artificielles
    c_phase1 = np.zeros(total_cols)
    for j in art_vars:
        c_phase1[j] = 1.0

    return c_phase1, A_ext, b.copy(), base, art_vars


# ─────────────────────────────────────────────
# Utilitaires tableau
# ─────────────────────────────────────────────

def _build_tableau(A_ext, b, c, base):
    """
    Construit le tableau du simplexe à partir de B^{-1}.

    Convention (minimisation) :
      - Ligne z : coûts réduits  r_j = c_j - c_B B^{-1} A_j
        → r_j < 0  ⟹  la variable j peut entrer (amélioration)
        → tous r_j ≥ 0  ⟹  optimum atteint
      - Colonne b ligne z : valeur courante z0 = c_B x_B  (stockée NÉGATIVE
        pour que -T[-1,-1] soit la valeur à maximiser / minimiser lisiblement)
    """
    m, n = A_ext.shape
    B = A_ext[:, base]
    B_inv = np.linalg.inv(B)

    x_B   = B_inv @ b
    c_B   = c[base]
    lam   = c_B @ B_inv                 # multiplicateurs  λ = c_B B^{-1}
    r     = c - lam @ A_ext             # coûts réduits  r_j = c_j - λ A_j
    z0    = float(c_B @ x_B)            # valeur objectif courante

    T = np.zeros((m + 1, n + 1))
    T[:m, :n] = B_inv @ A_ext
    T[:m, -1] = x_B
    T[-1, :n] = r
    T[-1, -1] = -z0                     # stocké négatif (convention tableau)
    return T


def _pivot(T, i_s, j_e):
    """Effectue un pivot sur l'élément T[i_s, j_e] (modifie en place)."""
    m = T.shape[0] - 1
    pivot_val = T[i_s, j_e]
    T[i_s, :] /= pivot_val
    for i in range(m + 1):
        if i != i_s:
            T[i, :] -= T[i, j_e] * T[i_s, :]


# ─────────────────────────────────────────────
# Phase I
# ─────────────────────────────────────────────

def run_phase1(c_phase1, A_ext, b, base, art_vars, max_iter=200):
    """
    Résout la Phase I (trouver un point de départ réalisable).
    Renvoie (iterations, base_finale, feasible).
    """
    iterations = []
    base = list(base)
    m, n = A_ext.shape
    T = _build_tableau(A_ext, b, c_phase1, base)

    for k in range(1, max_iter + 1):
        # Valeur objectif courante = -T[-1,-1]  (stocké négatif)
        obj_val = -float(T[-1, -1])
        it = SimplexIteration(
            iteration=k,
            phase=1,
            tableau=T.copy(),
            base=list(base),
            objective_value=obj_val
        )

        r = T[-1, :-1]   # coûts réduits  r_j = c_j - λ A_j

        # Optimalité : tous les coûts réduits ≥ 0
        if np.all(r >= -1e-9):
            it.entering = None
            it.leaving  = None
            iterations.append(it)
            feasible = abs(obj_val) < 1e-8
            return iterations, base, feasible

        # Variable entrante : coût réduit le plus négatif
        j_e = int(np.argmin(r))
        it.entering = j_e

        # Direction de déplacement
        d = T[:-1, j_e]
        if np.all(d <= 1e-12):
            it.leaving = None
            iterations.append(it)
            return iterations, base, False   # non borné → infaisable

        # Test du ratio
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = np.where(d > 1e-12, T[:-1, -1] / d, np.inf)
        i_s = int(np.argmin(ratios))
        it.leaving = base[i_s]
        iterations.append(it)

        base[i_s] = j_e
        _pivot(T, i_s, j_e)

    return iterations, base, False   # max iter dépassé


# ─────────────────────────────────────────────
# Phase II
# ─────────────────────────────────────────────

def run_phase2(c_original, A_ext, b, base, n_original, max_iter=200):
    """
    Résout la Phase II à partir d'une base réalisable.
    c_original : vecteur de coût sur les variables ORIGINALES (déjà signé pour min).
    Renvoie (iterations, solution, obj_value, status).
    """
    n_total = A_ext.shape[1]
    c_ext = np.zeros(n_total)
    c_ext[:len(c_original)] = c_original

    iterations = []
    base = list(base)
    m = A_ext.shape[0]
    T = _build_tableau(A_ext, b, c_ext, base)

    for k in range(1, max_iter + 1):
        obj_val = -float(T[-1, -1])   # valeur objectif courante (stockée négative)
        it = SimplexIteration(
            iteration=k,
            phase=2,
            tableau=T.copy(),
            base=list(base),
            objective_value=obj_val
        )

        r = T[-1, :-1]   # coûts réduits

        # Critère d'optimalité
        if np.all(r >= -1e-9):
            it.entering = None
            it.leaving  = None
            iterations.append(it)
            sol = np.zeros(n_total)
            sol[base] = T[:-1, -1]
            return iterations, sol[:n_original], obj_val, "optimal"

        j_e = int(np.argmin(r))
        it.entering = j_e

        d = T[:-1, j_e]
        if np.all(d <= 1e-12):
            it.leaving = None
            iterations.append(it)
            return iterations, None, None, "unbounded"

        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = np.where(d > 1e-12, T[:-1, -1] / d, np.inf)
        i_s = int(np.argmin(ratios))
        it.leaving = base[i_s]
        iterations.append(it)

        base[i_s] = j_e
        _pivot(T, i_s, j_e)

    return iterations, None, None, "max_iter"


# ─────────────────────────────────────────────
# Point d'entrée principal
# ─────────────────────────────────────────────

def solve(c: np.ndarray,
          A: np.ndarray,
          b: np.ndarray,
          signs: List[str],
          problem_type: str = "max",
          max_iter: int = 200) -> SimplexResult:
    """
    Résout un problème de programmation linéaire.

    Paramètres
    ----------
    c            : vecteur des coûts (1-D, taille n)
    A            : matrice des contraintes (m x n)
    b            : vecteur des second membres (1-D, taille m)
    signs        : liste de chaînes parmi {'<=', '>=', '='}
    problem_type : 'max' ou 'min'

    Retour
    ------
    SimplexResult
    """
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    n_original = len(c)

    # Toujours minimiser en interne
    c_min = -c if problem_type == "max" else c.copy()

    # ── Phase I ──────────────────────────────
    c1, A_ext, b_ext, base, art_vars = build_phase1_system(c_min, A, b, signs)
    iters_p1, base_after_p1, feasible = run_phase1(c1, A_ext, b_ext, base, art_vars)

    if not feasible:
        return SimplexResult(
            status="infeasible",
            message="Le problème est infaisable (Phase I ne converge pas vers 0).",
            iterations=iters_p1
        )

    # ── Phase II ─────────────────────────────
    iters_p2, sol, obj_val, status = run_phase2(
        c_min, A_ext, b_ext, base_after_p1, n_original, max_iter=max_iter
    )

    all_iters = iters_p1 + iters_p2

    if status == "unbounded":
        return SimplexResult(
            status="unbounded",
            message="Le problème est non borné.",
            iterations=all_iters
        )

    if status == "max_iter":
        return SimplexResult(
            status="max_iter",
            message=f"Limite d'itérations atteinte ({max_iter}). Augmentez max_iter.",
            iterations=all_iters
        )

    # Convertir la valeur optimale selon le type (max → inverser le signe)
    final_obj = (-obj_val) if problem_type == "max" else obj_val

    return SimplexResult(
        status="optimal",
        solution=sol,
        objective_value=final_obj,
        n_original=n_original,
        iterations=all_iters,
        message="Solution optimale trouvée."
    )
