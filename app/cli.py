#!/usr/bin/env python3
"""
cli.py — Interface en ligne de commande pour l'algorithme du simplexe.

Usage :
    python cli.py                        # mode interactif
    python cli.py --example belt         # exemple ceintures
    python cli.py --example production   # exemple production
    python cli.py --example equality     # contraintes d'égalité
"""

import argparse
import json
import sys
import numpy as np

# Ajout du dossier parent dans le path si on lance depuis app/
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from simplex import solve, format_tableau, print_result, variable_names


# ─────────────────────────────────────────────
# Exemples intégrés
# ─────────────────────────────────────────────

EXAMPLES = {
    "belt": {
        "description": "Fabrication de ceintures (maximisation)",
        "problem_type": "max",
        "c": [2, 1.5],
        "A": [[2, 1], [1, 1], [1, 0], [0, 1]],
        "b": [1000, 800, 400, 700],
        "signs": ["<=", "<=", "<=", "<="],
    },
    "production": {
        "description": "Problème de production (maximisation)",
        "problem_type": "max",
        "c": [3, 2],
        "A": [[1, 2], [2, 1], [1, 0], [0, 1]],
        "b": [14, 14, 6, 6],
        "signs": ["<=", "<=", "<=", "<="],
    },
    "equality": {
        "description": "Problème avec contraintes mixtes (minimisation)",
        "problem_type": "min",
        "c": [1, 6, 1, 5],
        "A": [[5, -4, 13, -2], [1, -1, 5, -1]],
        "b": [20, 8],
        "signs": ["=", "="],
    },
    "mixed": {
        "description": "Contraintes mixtes <=, >=, =",
        "problem_type": "max",
        "c": [5, 4, 3],
        "A": [[6, 4, 2], [3, 2, 5], [5, 6, 5]],
        "b": [240, 270, 420],
        "signs": ["<=", "<=", "<="],
    },
}


# ─────────────────────────────────────────────
# Saisie interactive
# ─────────────────────────────────────────────

def ask(prompt, validator=None, error_msg="Entrée invalide."):
    while True:
        try:
            val = input(prompt).strip()
            return validator(val) if validator else val
        except (ValueError, SyntaxError, KeyError):
            print(f"  ⚠  {error_msg}")


def interactive_input():
    print("\n" + "═" * 60)
    print("  SIMPLEXE — Saisie interactive")
    print("═" * 60)

    problem_type = ask(
        "Type de problème [max/min] : ",
        lambda s: s.lower() if s.lower() in ("max", "min") else (_ for _ in ()).throw(ValueError()),
        "Saisir 'max' ou 'min'."
    )

    c = ask(
        "Vecteur c (ex: [3, 2]) : ",
        lambda s: list(map(float, json.loads(s))),
        "Format attendu : liste JSON, ex [3, 2]"
    )

    A = ask(
        "Matrice A (ex: [[1, 2], [2, 1]]) : ",
        lambda s: [list(map(float, row)) for row in json.loads(s)],
        "Format attendu : matrice JSON, ex [[1,2],[2,1]]"
    )

    b = ask(
        "Vecteur b (ex: [4, 3]) : ",
        lambda s: list(map(float, json.loads(s))),
        "Format attendu : liste JSON, ex [4, 3]"
    )

    m = len(A)
    print(f"\nSigles des contraintes ({m} attendus) — options : <=  >=  =")
    signs = ask(
        f'Signes (ex: ["<=","<=","<="]) : ',
        lambda s: json.loads(s),
        'Format : liste JSON, ex ["<=","<="]'
    )

    return {
        "problem_type": problem_type,
        "c": c,
        "A": A,
        "b": b,
        "signs": signs,
    }


# ─────────────────────────────────────────────
# Résolution & affichage
# ─────────────────────────────────────────────

def run_problem(data: dict, show_tableaux: bool = True):
    c = np.array(data["c"], dtype=float)
    A = np.array(data["A"], dtype=float)
    b = np.array(data["b"], dtype=float)
    signs = data["signs"]
    problem_type = data.get("problem_type", "max")

    print(f"\n  Problème : {data.get('description', 'Personnalisé')}")
    print(f"  Type     : {problem_type.upper()}")
    print(f"  c = {c}")
    print(f"  A =\n{A}")
    print(f"  b = {b}")
    print(f"  Signes = {signs}")

    result = solve(c, A, b, signs, problem_type=problem_type)

    n_total = result.iterations[0].tableau.shape[1] - 1 if result.iterations else len(c)
    vnames = variable_names(len(c), n_total, signs)

    if show_tableaux and result.iterations:
        for it in result.iterations:
            print(format_tableau(it, vnames, problem_type))

    print_result(result, vnames, problem_type)


# ─────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Résolution de PL par l'algorithme du simplexe (Phase I & II)"
    )
    parser.add_argument(
        "--example", "-e",
        choices=list(EXAMPLES.keys()),
        help="Lancer un exemple prédéfini."
    )
    parser.add_argument(
        "--no-tableaux", action="store_true",
        help="N'affiche pas les tableaux intermédiaires."
    )
    parser.add_argument(
        "--list-examples", action="store_true",
        help="Liste les exemples disponibles."
    )
    args = parser.parse_args()

    if args.list_examples:
        print("\nExemples disponibles :")
        for key, ex in EXAMPLES.items():
            print(f"  --example {key:<12} : {ex['description']}")
        return

    show = not args.no_tableaux

    if args.example:
        run_problem(EXAMPLES[args.example], show_tableaux=show)
    else:
        data = interactive_input()
        run_problem(data, show_tableaux=show)


if __name__ == "__main__":
    main()
