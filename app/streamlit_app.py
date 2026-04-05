"""
streamlit_app.py — Interface web Streamlit pour l'algorithme du simplexe.

Lancement :
    streamlit run app/streamlit_app.py
"""

import json
import sys
import os
import numpy as np
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from simplex import solve, format_tableau, variable_names

# ─────────────────────────────────────────────
# Configuration de la page
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Simplexe — Deux Phases",
    page_icon=" ",
    layout="wide",
)

# ─────────────────────────────────────────────
# Style CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    .phase-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .phase1 { background: #dbeafe; color: #1d4ed8; }
    .phase2 { background: #dcfce7; color: #15803d; }

    .metric-box {
        background: linear-gradient(135deg, #0f3460, #16213e);
        color: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-box .label { font-size: 0.75rem; opacity: 0.7; text-transform: uppercase; letter-spacing: 0.08em; }
    .metric-box .value { font-size: 1.8rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; }

    .tableau-container {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        overflow-x: auto;
        margin-bottom: 1rem;
    }

    .pivot-info {
        background: #fef9c3;
        border-left: 3px solid #eab308;
        padding: 0.4rem 0.8rem;
        border-radius: 0 4px 4px 0;
        font-size: 0.82rem;
        margin-top: 0.3rem;
    }

    .stDataFrame { font-size: 0.82rem !important; }

    .status-optimal { color: #15803d; font-weight: 700; }
    .status-infeasible { color: #dc2626; font-weight: 700; }
    .status-unbounded { color: #d97706; font-weight: 700; }

    div[data-testid="stExpander"] { border: 1px solid #e2e8f0; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Exemples prédéfinis
# ─────────────────────────────────────────────
EXAMPLES = {
    "Aucun (saisie libre)": None,
    " Fabrication ceintures (max)": {
        "problem_type": "max", "c": "[2, 1.5]",
        "A": "[[2, 1], [1, 1], [1, 0], [0, 1]]",
        "b": "[1000, 800, 400, 700]",
        "signs": '["<=", "<=", "<=", "<="]',
    },
    " Production (max)": {
        "problem_type": "max", "c": "[3, 2]",
        "A": "[[1, 2], [2, 1], [1, 0], [0, 1]]",
        "b": "[14, 14, 6, 6]",
        "signs": '["<=", "<=", "<=", "<="]',
    },
    " Égalités (min)": {
        "problem_type": "min", "c": "[1, 6, 1, 5]",
        "A": "[[5, -4, 13, -2], [1, -1, 5, -1]]",
        "b": "[20, 8]",
        "signs": '["=", "="]',
    },
    " Contraintes mixtes (max)": {
        "problem_type": "max", "c": "[5, 4, 3]",
        "A": "[[6, 4, 2], [3, 2, 5], [5, 6, 5]]",
        "b": "[240, 270, 420]",
        "signs": '["<=", "<=", "<="]',
    },
}


# ─────────────────────────────────────────────
# Affichage d'un tableau sous forme de DataFrame
# ─────────────────────────────────────────────
def render_tableau(it, var_names):
    T = it.tableau
    m = T.shape[0] - 1
    n = T.shape[1] - 1

    cols = [var_names[j] if j < len(var_names) else f"v{j+1}" for j in range(n)] + ["b"]
    rows = [var_names[it.base[i]] if it.base[i] < len(var_names) else f"v{it.base[i]+1}" for i in range(m)]
    rows.append("z")

    df = pd.DataFrame(
        np.round(T, 5),
        index=rows,
        columns=cols,
    )

    # Highlight pivot column & row
    def highlight(s):
        styles = [""] * len(s)
        return styles

    phase_cls = "phase1" if it.phase == 1 else "phase2"
    phase_label = f"Phase {it.phase}"

    st.markdown(
        f'<span class="phase-badge {phase_cls}">{phase_label}</span> '
        f'<b>Itération {it.iteration}</b> — '
        f'<span style="color:#64748b;font-size:0.85rem">z = {it.objective_value:.5f}</span>',
        unsafe_allow_html=True,
    )
    st.dataframe(df, use_container_width=True)

    if it.entering is not None:
        e_name = var_names[it.entering] if it.entering < len(var_names) else f"v{it.entering+1}"
        l_name = (var_names[it.leaving] if it.leaving is not None and it.leaving < len(var_names) else "—")
        st.markdown(
            f'<div class="pivot-info">→ Entrante : <b>{e_name}</b> &nbsp;|&nbsp; Sortante : <b>{l_name}</b></div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# Interface principale
# ─────────────────────────────────────────────
st.markdown('<p class="main-title"> Algorithme du Simplexe</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Méthode des deux phases — Phase I (point réalisable) + Phase II (optimisation)</p>', unsafe_allow_html=True)

col_input, col_result = st.columns([2, 3], gap="large")

with col_input:
    st.subheader("Données du problème")

    example_key = st.selectbox("Charger un exemple", list(EXAMPLES.keys()))
    ex = EXAMPLES[example_key]

    problem_type = st.selectbox(
        "Type d'optimisation",
        ["max", "min"],
        index=0 if (ex is None or ex["problem_type"] == "max") else 1,
    )

    c_default = ex["c"] if ex else "[3, 2]"
    A_default = ex["A"] if ex else "[[1, 2], [2, 1]]"
    b_default = ex["b"] if ex else "[4, 3]"
    s_default = ex["signs"] if ex else '["<=", "<="]'

    c_input = st.text_input("Vecteur objectif c (JSON)", value=c_default)
    A_input = st.text_area("Matrice A (JSON, une ligne = une contrainte)", value=A_default, height=120)
    b_input = st.text_input("Vecteur b (JSON)", value=b_default)
    s_input = st.text_input('Signes des contraintes (JSON, options: "<=", ">=", "=")', value=s_default)

    show_tableaux = st.checkbox("Afficher les tableaux intermédiaires", value=True)
    show_phase1 = st.checkbox("Inclure les tableaux de Phase I", value=True)

    solve_btn = st.button("  Résoudre", use_container_width=True, type="primary")

# ─────────────────────────────────────────────
# Résolution
# ─────────────────────────────────────────────
with col_result:
    if solve_btn:
        try:
            c_arr = np.array(json.loads(c_input), dtype=float)
            A_arr = np.array(json.loads(A_input), dtype=float)
            b_arr = np.array(json.loads(b_input), dtype=float)
            signs = json.loads(s_input)

            # Validations
            if A_arr.shape[1] != len(c_arr):
                st.error("Le nombre de colonnes de A doit correspondre à la taille de c.")
                st.stop()
            if A_arr.shape[0] != len(b_arr):
                st.error("Le nombre de lignes de A doit correspondre à la taille de b.")
                st.stop()
            if len(signs) != A_arr.shape[0]:
                st.error("Le nombre de signes doit correspondre au nombre de contraintes.")
                st.stop()

            with st.spinner("Résolution en cours…"):
                result = solve(c_arr, A_arr, b_arr, signs, problem_type=problem_type)

            n_total = result.iterations[0].tableau.shape[1] - 1 if result.iterations else len(c_arr)
            vnames = variable_names(len(c_arr), n_total, signs)

            # ── Résultat ──────────────────────────────
            st.subheader("Résultat")

            if result.status == "optimal":
                st.markdown('<span class="status-optimal"> Solution optimale trouvée</span>', unsafe_allow_html=True)

                # Métriques
                mcol1, mcol2 = st.columns(2)
                with mcol1:
                    st.markdown(
                        f'<div class="metric-box"><div class="label">Valeur optimale</div>'
                        f'<div class="value">{result.objective_value:.4f}</div></div>',
                        unsafe_allow_html=True,
                    )
                with mcol2:
                    p1 = sum(1 for it in result.iterations if it.phase == 1)
                    p2 = sum(1 for it in result.iterations if it.phase == 2)
                    st.markdown(
                        f'<div class="metric-box"><div class="label">Itérations (I / II)</div>'
                        f'<div class="value">{p1} / {p2}</div></div>',
                        unsafe_allow_html=True,
                    )

                # Solution
                st.markdown("**Variables de décision :**")
                sol_df = pd.DataFrame({
                    "Variable": [vnames[i] for i in range(len(result.solution))],
                    "Valeur": [round(v, 6) for v in result.solution],
                })
                st.dataframe(sol_df, use_container_width=True, hide_index=True)

            elif result.status == "infeasible":
                st.markdown('<span class="status-infeasible"> Problème infaisable</span>', unsafe_allow_html=True)
                st.info(result.message)
            elif result.status == "unbounded":
                st.markdown('<span class="status-unbounded"> Problème non borné</span>', unsafe_allow_html=True)
                st.info(result.message)

            # ── Tableaux ──────────────────────────────
            if show_tableaux and result.iterations:
                st.divider()
                st.subheader("Tableaux du simplexe")

                iters_to_show = result.iterations
                if not show_phase1:
                    iters_to_show = [it for it in iters_to_show if it.phase == 2]

                for it in iters_to_show:
                    with st.expander(
                        f"Phase {it.phase} — Itération {it.iteration}  |  z = {it.objective_value:.5f}",
                        expanded=(it == iters_to_show[-1])
                    ):
                        render_tableau(it, vnames)

        except json.JSONDecodeError as e:
            st.error(f"Erreur de format JSON : {e}")
        except Exception as e:
            st.error(f"Erreur inattendue : {e}")
            import traceback
            st.code(traceback.format_exc())

    else:
        st.info("  Remplissez les données et cliquez sur **Résoudre**.")
        st.markdown("""
        **Format attendu :**

        - **c** : liste des coûts, ex : `[3, 2]`
        - **A** : matrice des contraintes, ex : `[[1, 2], [2, 1]]`
        - **b** : second membre, ex : `[4, 3]`
        - **Signes** : `["<=", ">=", "="]` selon les contraintes

        **Méthode :**

        1. **Phase I** — Construction d'une solution de base réalisable via des variables artificielles
        2. **Phase II** — Optimisation du vrai problème depuis ce point de départ
        """)


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.markdown(
    '<p style="text-align:center;color:#94a3b8;font-size:0.8rem;">'
    'Algorithme du Simplexe — Méthode des deux phases | Implémentation Python'
    '</p>',
    unsafe_allow_html=True,
)
