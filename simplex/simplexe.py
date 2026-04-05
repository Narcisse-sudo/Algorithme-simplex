"""
Algorithme du Simplexe en deux phases
======================================
Forme standard : min z = c^T x,  Ax = b,  x >= 0

Supporte les contraintes  <=,  >= ou  =
Conversion automatique max -> min (c <- -c)

Convention des coûts réduits :
    c_bar_j = c_j - c_B^T B^{-1} A_j
Optimum si tous les c_bar_j >= 0  (minimisation).
"""

import numpy as np

EPS = 1e-9


# ─────────────────────────────────────────────────────────
# Noms des variables
# ─────────────────────────────────────────────────────────

def noms_variables(var_types):
    noms, cnt = [], {"slack": 0, "surplus": 0, "artificial": 0}
    for v in var_types:
        t = v["type"]
        if t == "orig":
            noms.append(f"x{len([x for x in noms if not x.startswith(('s','e','a'))])+1}")
        elif t == "slack":
            cnt["slack"] += 1; noms.append(f"s{cnt['slack']}")
        elif t == "surplus":
            cnt["surplus"] += 1; noms.append(f"e{cnt['surplus']}")
        else:
            cnt["artificial"] += 1; noms.append(f"a{cnt['artificial']}")
    return noms


# ─────────────────────────────────────────────────────────
# Affichage du tableau
# ─────────────────────────────────────────────────────────

def afficher_tableau(tab, b, base, c_bar, z0,
                     var_names, phase, iteration,
                     entering=None, leaving=None,
                     pivot_row=None, pivot_col=None, ratios=None):
    m, total = tab.shape
    W = 9
    ncols = total + 2 + (1 if ratios is not None else 0)
    sep = "─" * (8 + W * ncols)
    ph = "I" if phase == 1 else "II"
    print(f"\n{'='*60}")
    print(f"  Phase {ph} · Itération {iteration}")
    if entering is not None:
        print(f"  Entrante : {var_names[entering]}   Sortante : {var_names[leaving]}")
    print(sep)
    # en-tête
    h = f"  {'Base':>6} |"
    for nm in var_names: h += f"{nm:>{W}}"
    h += f" |{'b':>{W}}"
    if ratios is not None: h += f" |{'theta':>{W-1}}"
    print(h)
    print(sep)
    # lignes
    for i in range(m):
        row = f"  {var_names[base[i]]:>6} |"
        for j in range(total):
            v = tab[i, j]
            if pivot_row == i and pivot_col == j:
                row += f"[{v:5.3f}]  "
            else:
                row += f"{v:{W}.4f}"
        row += f" |{b[i]:{W}.4f}"
        if ratios is not None:
            r = ratios[i]
            row += f" |{r:{W-1}.4f}" if r < np.inf else f" |{'---':>{W-1}}"
        print(row)
    print(sep)
    # coûts réduits
    cr = f"  {'c_j':>6} |"
    for j in range(total): cr += f"{c_bar[j]:{W}.4f}"
    cr += f" |{z0:{W}.4f}"
    if ratios is not None: cr += f" |{'':{W-1}}"
    print(cr)
    print(sep)


# ─────────────────────────────────────────────────────────
# Pivot de Gauss-Jordan
# ─────────────────────────────────────────────────────────

def pivot(tab, b, base, pr, pc):
    tab[pr] /= tab[pr, pc]
    b[pr]   /= tab[pr, pc] if tab[pr, pc] != 1.0 else 1.0  # already divided
    # correction: divide before loop
    piv = tab[pr, pc]   # = 1 after line above only if piv==1; redo correctly
    tab[pr] = tab[pr].copy()  # no-op, just ensures contiguous
    for i in range(tab.shape[0]):
        if i != pr:
            f = tab[i, pc]
            tab[i] -= f * tab[pr]
            b[i]   -= f * b[pr]
    base[pr] = pc


def pivot_correct(tab, b, base, pr, pc):
    """Pivot propre."""
    piv = tab[pr, pc]
    tab[pr] /= piv
    b[pr]   /= piv
    for i in range(tab.shape[0]):
        if i != pr:
            f = tab[i, pc]
            tab[i] -= f * tab[pr]
            b[i]   -= f * b[pr]
    base[pr] = pc


# ─────────────────────────────────────────────────────────
# Coûts réduits  c_bar_j = c_j - c_B B^{-1} A_j
# ─────────────────────────────────────────────────────────

def couts_reduits(tab, b, base, cost):
    c_B   = cost[base]
    c_bar = cost - c_B @ tab
    z0    = float(c_B @ b)
    return c_bar, z0


# ─────────────────────────────────────────────────────────
# Boucle simplexe
# ─────────────────────────────────────────────────────────

def boucle_simplexe(tab, b, base, cost, var_names, phase, forbidden=None):
    """
    forbidden : ensemble d'indices de colonnes interdites à l'entrée
                (utilisé en Phase II pour bloquer les variables artificielles)
    """
    if forbidden is None:
        forbidden = set()
    total = tab.shape[1]

    for iteration in range(1, 501):
        c_bar, z0 = couts_reduits(tab, b, base, cost)

        candidates = [
            (c_bar[j], j)
            for j in range(total)
            if j not in base and j not in forbidden and c_bar[j] < -EPS
        ]

        if not candidates:
            afficher_tableau(tab, b, base, c_bar, z0, var_names, phase, iteration)
            print("  >> Optimal : tous les c_j >= 0\n")
            return True, z0

        je = min(candidates)[1]
        col = tab[:, je]
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = np.where(col > EPS, b / col, np.inf)

        if np.all(ratios == np.inf):
            afficher_tableau(tab, b, base, c_bar, z0, var_names, phase, iteration)
            print("  >> Probleme non borne.\n")
            return False, None

        is_ = int(np.argmin(ratios))
        leaving = base[is_]

        afficher_tableau(tab, b, base, c_bar, z0, var_names, phase, iteration,
                         entering=je, leaving=leaving,
                         pivot_row=is_, pivot_col=je, ratios=ratios)

        pivot_correct(tab, b, base, is_, je)

    print("  >> Limite d'iterations atteinte.\n")
    return False, None


# ─────────────────────────────────────────────────────────
# Construction de la forme standard
# ─────────────────────────────────────────────────────────

def forme_standard(c_orig, A, b, signes, type_obj):
    m, n = A.shape
    c = -c_orig.copy() if type_obj == "max" else c_orig.copy()

    var_types = [{"type": "orig"} for _ in range(n)]
    cols, base, art_cols = [A[:, j].copy() for j in range(n)], [], []
    total = n

    for i in range(m):
        ei = np.zeros(m)
        ei[i] = 1.0
        if signes[i] == "<=":
            cols.append(ei.copy())
            var_types.append({"type": "slack"})
            base.append(total); total += 1
        elif signes[i] == ">=":
            cols.append(-ei.copy())
            var_types.append({"type": "surplus"}); total += 1
            cols.append(ei.copy())
            var_types.append({"type": "artificial"})
            art_cols.append(total); base.append(total); total += 1
        elif signes[i] == "=":
            cols.append(ei.copy())
            var_types.append({"type": "artificial"})
            art_cols.append(total); base.append(total); total += 1

    tab   = np.column_stack(cols).astype(float)
    b_vec = b.astype(float).copy()
    c_ext = np.zeros(total)
    c_ext[:n] = c

    return tab, b_vec, base, c_ext, art_cols, var_types


# ─────────────────────────────────────────────────────────
# Solveur principal
# ─────────────────────────────────────────────────────────

def simplexe(c_orig, A, b, signes, type_obj="min"):
    """
    Resout un probleme de PL par la methode du simplexe en deux phases.

    Parametres
    ----------
    c_orig   : array_like (n,)      coefficients objectif
    A        : array_like (m, n)    matrice des contraintes
    b        : array_like (m,)      second membre  (b_i >= 0 requis)
    signes   : list of str          '<=' | '>=' | '='
    type_obj : str                  'min' ou 'max'

    Retour
    ------
    x_opt : ndarray | None
    z_opt : float   | None
    """
    c_orig = np.array(c_orig, dtype=float)
    A      = np.array(A,      dtype=float)
    b      = np.array(b,      dtype=float)
    m, n   = A.shape

    if np.any(b < 0):
        raise ValueError("Toutes les valeurs de b doivent etre >= 0.")
    if len(signes) != m:
        raise ValueError(f"Il faut {m} signes, {len(signes)} fournis.")

    print("\n" + "="*60)
    print(f"  {type_obj} z = c^T x   |   {n} variables, {m} contraintes")
    print("="*60)

    tab, b_vec, base, c_ext, art_cols, var_types = \
        forme_standard(c_orig, A, b, signes, type_obj)
    var_names = noms_variables(var_types)
    art_set   = set(art_cols)

    # ── Phase I ───────────────────────────────────────────
    if art_cols:
        print("\n" + "="*60)
        print("  PHASE I  --  Recherche d'une base realisable")
        print("="*60)

        c_p1 = np.zeros(len(var_types))
        for j in art_cols:
            c_p1[j] = 1.0

        ok, z1 = boucle_simplexe(tab, b_vec, base, c_p1, var_names, phase=1)
        if not ok:
            return None, None
        if abs(z1) > 1e-6:
            print(f"  INFAISABLE  (z_I = {z1:.4g} != 0)")
            return None, None

        # Expulser les artificielles encore en base
        for j in art_cols:
            if j in base:
                row = base.index(j)
                swapped = False
                for k in range(n):
                    if k not in base and abs(tab[row, k]) > EPS:
                        pivot_correct(tab, b_vec, base, row, k)
                        swapped = True; break
                if not swapped:
                    print("  Note : contrainte redondante, artificielle conservee.")

    # ── Phase II ──────────────────────────────────────────
    print("\n" + "="*60)
    print("  PHASE II  --  Optimisation")
    print("="*60)

    # Les colonnes artificielles sont interdites en Phase II
    ok2, _ = boucle_simplexe(tab, b_vec, base, c_ext, var_names,
                              phase=2, forbidden=art_set)
    if not ok2:
        return None, None

    # Extraction de la solution
    sol = np.zeros(len(var_types))
    for i, j in enumerate(base):
        sol[j] = b_vec[i]

    x_opt = sol[:n]
    z_opt = float(c_orig @ x_opt)

    bar = "="*60
    print(f"\n{bar}")
    print("  SOLUTION OPTIMALE")
    print(f"{'─'*60}")
    for i in range(n):
        print(f"  x{i+1} = {x_opt[i]:.6f}")
    print(f"\n  {type_obj} z = {z_opt:.6f}")
    print(f"{bar}\n")

    return x_opt, z_opt


# ─────────────────────────────────────────────────────────
# Exemples
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n### Ex 1 : max 3x1 + 2x2  (<=)")
    simplexe([3, 2],
             [[1, 2], [2, 1], [1, 0]],
             [14, 14, 6],
             ["<=", "<=", "<="], type_obj="max")

    print("\n### Ex 2 : min 2x1 + 3x2  (>=)")
    simplexe([2, 3],
             [[1, 1], [1, 2]],
             [4, 6],
             [">=", ">="], type_obj="min")

    print("\n### Ex 3 : max 5x1 + 4x2 + 3x3  (<=)")
    simplexe([5, 4, 3],
             [[6, 4, 2], [3, 2, 5], [5, 6, 5]],
             [240, 270, 420],
             ["<=", "<=", "<="], type_obj="max")

    print("\n### Ex 4 : max x1 + 2x2  (mixte <=, =)")
    simplexe([1, 2],
             [[1, 1], [2, 1]],
             [10, 14],
             ["<=", "="], type_obj="max")  
