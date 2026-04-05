"""
simplex — Implémentation de l'algorithme du simplexe à deux phases.
"""

from .core import solve, SimplexResult, SimplexIteration
from .display import format_tableau, print_result, variable_names

__all__ = [
    "solve",
    "SimplexResult",
    "SimplexIteration",
    "format_tableau",
    "print_result",
    "variable_names",
]
