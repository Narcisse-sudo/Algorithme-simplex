"""
display.py — Utilitaires d'affichage du tableau du simplexe.
"""

import numpy as np
from typing import List, Optional
from .core import SimplexIteration, SimplexResult


# ─────────────────────────────────────────────
# Nommage des variables
# ─────────────────────────────────────────────

def variable_names(n_original: int, n_total: int, signs: List[str]) -> List[str]:
    """
    Génère les noms de toutes les colonnes (x1…, s1…, e1…, a1…).
    """
    names = [f"x{i+1}" for i in range(n_original)]
    slack_idx = 1
    excess_idx = 1
    art_idx = 1
    for sign in signs:
        if sign == "<=":
            names.append(f"s{slack_idx}")
            slack_idx += 1
        elif sign == ">=":
            names.append(f"e{excess_idx}")
            excess_idx += 1
            names.append(f"a{art_idx}")
            art_idx += 1
        elif sign == "=":
            names.append(f"a{art_idx}")
            art_idx += 1
    # Compléter si besoin
    while len(names) < n_total:
        names.append(f"v{len(names)+1}")
    return names


# ─────────────────────────────────────────────
# Affichage texte (CLI)
# ─────────────────────────────────────────────

def format_tableau(it: SimplexIteration,
                   var_names: List[str],
                   problem_type: str = "max") -> str:
    """Retourne une représentation textuelle d'un tableau du simplexe."""
    T = it.tableau
    m = T.shape[0] - 1
    n = T.shape[1] - 1
    base = it.base

    col_w = 10
    sep = "+" + ("-" * col_w + "+") * (n + 2)

    lines = []
    phase_label = f"Phase {it.phase}"
    lines.append(f"\n{'─'*60}")
    lines.append(f"  {phase_label} — Itération {it.iteration}   "
                 f"(obj = {it.objective_value:+.4f})")
    lines.append(f"{'─'*60}")

    # En-tête colonnes
    header = f"{'Base':>{col_w}}"
    for j in range(n):
        lbl = var_names[j] if j < len(var_names) else f"v{j+1}"
        header += f"{lbl:>{col_w}}"
    header += f"{'b':>{col_w}}"
    lines.append(header)
    lines.append("─" * len(header))

    # Lignes des contraintes
    for i in range(m):
        base_lbl = var_names[base[i]] if base[i] < len(var_names) else f"v{base[i]+1}"
        row = f"{base_lbl:>{col_w}}"
        for j in range(n):
            row += f"{T[i, j]:>{col_w}.4f}"
        row += f"{T[i, -1]:>{col_w}.4f}"
        lines.append(row)

    lines.append("─" * len(header))

    # Ligne des coûts réduits
    obj_lbl = "z (min)" if problem_type == "min" else "z"
    row = f"{obj_lbl:>{col_w}}"
    for j in range(n):
        row += f"{T[-1, j]:>{col_w}.4f}"
    row += f"{T[-1, -1]:>{col_w}.4f}"
    lines.append(row)

    # Pivot info
    if it.entering is not None:
        e_name = var_names[it.entering] if it.entering < len(var_names) else f"v{it.entering+1}"
        l_name = var_names[it.leaving] if it.leaving is not None and it.leaving < len(var_names) else "—"
        lines.append(f"\n  → Entrante : {e_name}   Sortante : {l_name}")

    return "\n".join(lines)


def print_result(result: SimplexResult,
                 var_names: Optional[List[str]] = None,
                 problem_type: str = "max",
                 verbose: bool = True) -> None:
    """Affiche le résultat complet dans le terminal."""

    if var_names is None:
        n = result.n_original
        var_names = [f"x{i+1}" for i in range(n)]

    print("\n" + "═" * 60)
    print("  RÉSULTAT DU SIMPLEXE")
    print("═" * 60)

    if result.status == "optimal":
        print(f"   {result.message}")
        print(f"\n  Valeur optimale  : {result.objective_value:.6f}")
        print("\n  Solution :")
        for i, v in enumerate(result.solution):
            lbl = var_names[i] if i < len(var_names) else f"x{i+1}"
            print(f"    {lbl} = {v:.6f}")
    elif result.status == "unbounded":
        print(f"    {result.message}")
    elif result.status == "infeasible":
        print(f"   {result.message}")
    else:
        print(f"   {result.message}")

    print("\n" + "═" * 60)

    if verbose:
        total_p1 = sum(1 for it in result.iterations if it.phase == 1)
        total_p2 = sum(1 for it in result.iterations if it.phase == 2)
        print(f"  Itérations Phase I  : {total_p1}")
        print(f"  Itérations Phase II : {total_p2}")
        print("═" * 60)
