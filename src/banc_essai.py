"""Réglage de la stratégie chauffeur SANS les scénarios.

1. Analyse linéaire sur TOUTES les densités possibles  -> choix de b
2. Banc d'essai à 2 véhicules (manœuvres types)         -> choix de margin, b_c, a_lift, b_lift

Lancer depuis le dossier src :  python3 banc_essai.py

"""

import itertools
import numpy as np
from strategies import CHAUFFEUR, IDM, SERRE
from circuit_template import STRATEGIES

A_MAX, B_MAX, V_LIM = 3.0, 9.0, 30.0


def f(p, s, v, dv):
    """La stratégie évaluée pour UNE voiture."""
    return float(
        STRATEGIES[p["strat"]](np.array([s]), np.array([v]), np.array([dv]), p)[0]
    )


def v_eq(p, s_e):
    """Vitesse d'équilibre : f(s_e, v_e, 0) = 0, par dichotomie."""
    lo, hi = 0.0, V_LIM
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(p, s_e, m, 0.0) > 0 else (lo, m)
    return (lo + hi) / 2


def derivees(p, s_e, eps=1e-6):
    """f_s, f_v, f_dv à l'équilibre (différences finies centrées)."""
    v = v_eq(p, s_e)
    fs = (f(p, s_e + eps, v, 0) - f(p, s_e - eps, v, 0)) / (2 * eps)
    fv = (f(p, s_e, v + eps, 0) - f(p, s_e, v - eps, 0)) / (2 * eps)
    fdv = (f(p, s_e, v, eps) - f(p, s_e, v, -eps)) / (2 * eps)
    return v, fs, fv, fdv


def manoeuvres(p_ref):
    """Liste de (s0, v_suiveur0, v_leader0, profil d'accélération du leader a_l(t))."""
    M = []
    # A. freinage d'urgence du leader depuis l'équilibre (comme un S3 générique)
    for s_e in (5, 10, 20, 40):
        v = v_eq(p_ref, s_e)
        M.append(("A", s_e, v, v, lambda t: -B_MAX if t < 3 else 0.0))
    # B. approche d'un véhicule plus lent (le leader roule à vitesse constante)
    for gap0, v_l, dv in itertools.product((20.0, 40.0), (5, 10, 15), (3, 6, 10)):
        M.append(("B", gap0, v_l + dv, v_l, lambda t: 0.0))
    # C. leader qui ralentit doucement (-1 m/s² de 20 à 10 m/s)
    s_e = 30.0
    v = v_eq(p_ref, s_e)
    M.append(("C", s_e, v, v, lambda t: -1.0 if t < 10 else 0.0))
    return M


def simuler(p, M, T=80.0, dt=0.05):
    n = len(M)
    s = np.array([m[1] for m in M], float)
    v = np.array([m[2] for m in M], float)
    vl = np.array([m[3] for m in M], float)  # vitesses des leaders
    # ce qu on va mesurer:
    smin = s.copy()
    dmax = np.zeros(n)
    jmax = np.zeros(n)
    a_prev = np.zeros(n)
    col = np.zeros(n, bool)

    for k in range(int(T / dt)):
        t = k * dt
        al = np.array([m[4](t) for m in M])  # accélération imposée du leader
        al = np.where((vl <= 0) & (al < 0), 0.0, al)  # leader ne peut pas reculer

        a = np.clip(
            STRATEGIES[p["strat"]](s, v, vl - v, p), -B_MAX, A_MAX
        )  # réaction du suiveur
        a = np.where(
            (v <= 0) & (a < 0), 0.0, a
        )  # limites physiques: pas de vitesse négative

        if k > 0:
            jmax = np.maximum(
                jmax, np.abs(a - a_prev) / dt
            )  # jerk = variation d'accélération entre deux pas de temps
        a_prev = a

        # par euler explicite, pour mettre à jour les vitesses
        v_new = np.clip(v + a * dt, 0, V_LIM)  # nouvelle vitesse
        vl_new = np.clip(vl + al * dt, 0, V_LIM)
        s = s + (vl + vl_new) / 2 * dt - (v + v_new) / 2 * dt  # nouvelle écart
        v, vl = v_new, vl_new

        col |= s < 0  # colision ?
        smin = np.minimum(smin, s)  # écart le plus petit rencontré
        dmax = np.maximum(dmax, -a)  # freinage le plus fort subi

    typ = np.array([m[0] for m in M])
    sel = lambda x, T, op: op(x[typ == T]) if np.any(typ == T) else np.nan
    return {
        "collision": col.any(),
        "gap_min_A": sel(smin, "A", np.min),
        "gap_min_B": sel(smin, "B", np.min),
        "D_A": sel(dmax, "A", np.max),
        "D_B": sel(dmax, "B", np.max),
        "D_C": sel(dmax, "C", np.max),
        "J_B": sel(jmax, "B", np.max),
    }


def stable_partout(p, s_grid=np.linspace(2.5, 100, 60)):
    """Pire valeur du critère de stabilité de file sur toutes les densités (> 0 : stable partout)."""
    out = []
    for s in s_grid:
        _, fs, fv, fdv = derivees(p, s)
        out.append(fv**2 - 2 * fv * fdv - 2 * fs)
    return min(out)


def tester_chauffeur():

    M = manoeuvres(IDM)
    print("--- étape 1 : b")  # choix de b
    for b in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        print(
            f"b={b}: critère min (s_e de 2.5 à 100 m) = {stable_partout({**CHAUFFEUR, 'b': b}):+.4f}"
        )

    print("\n--- détail A par densité")
    for nom, p in (
        ("IDM", IDM),
        ("Chauffeur actuel", CHAUFFEUR),
        ("Ch b=.5 margin=2", {**CHAUFFEUR, "b": 0.5, "margin": 2.0}),
    ):
        for m in [x for x in M if x[0] == "A"]:
            r = simuler(p, [m])
            print(
                nom,
                "s_e=",
                m[1],
                "v=",
                round(m[2], 1),
                "Dmax=",
                round(float(r["D_A"]), 2),
                "gapmin=",
                round(float(r["gap_min_A"]), 2),
            )
    print("\nIDM      ", {k: round(float(v), 2) for k, v in simuler(IDM, M).items()})
    print(
        "Actuel   ", {k: round(float(v), 2) for k, v in simuler(CHAUFFEUR, M).items()}
    )
    print("\n--- étape 2 : effet d'UN paramètre à la fois (base : b=0.5, reste actuel)")
    base = {**CHAUFFEUR, "b": 0.5, "margin": 2.0}
    grille = {
        "a_lift": (0.0, 0.3, 0.5, 0.8, 1.2),
        "b_lift": (0.1, 0.3, 1.0, 3.0),
        "b_c": (1.0, 1.5, 2.0, 3.0),
        "margin": (0.5, 1.0, 2.0, 3.0, 5.0),
    }
    for k, vals in grille.items():
        for x in vals:
            r = simuler({**base, k: x}, M)
            print(f"{k}={x}: " + " ".join(f"{a}={float(b):.2f}" for a, b in r.items()))

    print("\n--- valeurs actuelles vs proposées")
    propose = {**CHAUFFEUR, "b": 0.5, "margin": 2.0, "b_c": 1.5}
    for nom, p in (("IDM", IDM), ("Actuel", CHAUFFEUR), ("Proposé", propose)):
        print(
            f"{nom:8s} stabilité min = {stable_partout(p):+.4f}  ",
            {k: round(float(v), 2) for k, v in simuler(p, M).items()},
        )


def tester_serre():
    """Réglage de serre : on compare les variantes du garde-fou,
    puis on fait varier UN paramètre à la fois."""
    M = manoeuvres(SERRE)  # manœuvres construites à partir de l'équilibre de SERRE

    print("=== serre : effet du garde-fou ===")
    variantes = {
        "IDM réf.": IDM,
        "serre sans garde-fou": {**SERRE, "seuil": np.inf},
        "serre marge fixe": {**SERRE, "tau_r": 0.0},
        "serre anticipé (actuel)": SERRE,
    }
    for nom, p in variantes.items():
        r = simuler(p, M)
        print(
            f"{nom:24s} stabilité = {stable_partout(p):+.3f}  ",
            {k: round(float(x), 2) for k, x in r.items()},
        )

    print("\n=== serre : un paramètre à la fois ===")
    grille = {
        "tau_r": (0.0, 0.3, 0.5, 0.8, 1.0),
        "seuil": (0.5, 1.0, 2.0),
        "T": (0.6, 0.8, 1.0),
    }
    for k, valeurs in grille.items():
        for x in valeurs:
            p = {**SERRE, k: x}
            r = simuler(p, M)
            print(
                f"{k}={x}: stab={stable_partout(p):+.3f} "
                + " ".join(f"{a}={float(b):.2f}" for a, b in r.items())
            )


# aide de l'ia pour m'aider à la conception de ce bloc de tests
if __name__ == "__main__":
    tester_serre()

