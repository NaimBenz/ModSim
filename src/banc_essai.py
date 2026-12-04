"""Réglage de la stratégie chauffeur SANS les scénarios.

1. Analyse linéaire sur TOUTES les densités possibles  -> choix de b
2. Banc d'essai à 2 véhicules (manœuvres types)         -> choix de margin, b_c, a_lift, b_lift

Lancer depuis le dossier src :  python3 banc_essai.py
"""
import itertools
import numpy as np
from strategies import CHAUFFEUR, IDM
from circuit_template import STRATEGIES

A_MAX, B_MAX, V_LIM = 3.0, 9.0, 30.0


def f(p, s, v, dv):
    """La stratégie évaluée pour UNE voiture."""
    return float(STRATEGIES[p["strat"]](np.array([s]), np.array([v]), np.array([dv]), p)[0])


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
    s_e = 30.0; v = v_eq(p_ref, s_e)
    M.append(("C", s_e, v, v, lambda t: -1.0 if t < 10 else 0.0))
    return M

def simuler(p, M, T=80.0, dt=0.05):
    n = len(M)
    s = np.array([m[1] for m in M], float)
    v = np.array([m[2] for m in M], float)
    vl = np.array([m[3] for m in M], float)#vitesses des leaders
    #ce qu on va mesurer:
    smin = s.copy()
    dmax = np.zeros(n)
    jmax = np.zeros(n)
    a_prev = np.zeros(n)
    col = np.zeros(n, bool)

    for k in range(int(T / dt)):
        t = k * dt
        al = np.array([m[4](t) for m in M])
        al = np.where((vl <= 0) & (al < 0), 0.0, al)
        a = np.clip(STRATEGIES[p["strat"]](s, v, vl - v, p), -B_MAX, A_MAX)
        a = np.where((v <= 0) & (a < 0), 0.0, a)
        if k > 0: jmax = np.maximum(jmax, np.abs(a - a_prev) / dt)
        a_prev = a
        v_new = np.clip(v + a * dt, 0, V_LIM); vl_new = np.clip(vl + al * dt, 0, V_LIM)
        s = s + (vl + vl_new) / 2 * dt - (v + v_new) / 2 * dt
        v, vl = v_new, vl_new
        col |= s < 0; smin = np.minimum(smin, s); dmax = np.maximum(dmax, -a)
    typ = np.array([m[0] for m in M])
    sel = lambda x, T, op: op(x[typ == T]) if np.any(typ == T) else np.nan
    return {"collision": col.any(), "gap_min_A": sel(smin, "A", np.min), "gap_min_B": sel(smin, "B", np.min),
            "D_A": sel(dmax, "A", np.max), "D_B": sel(dmax, "B", np.max), "D_C": sel(dmax, "C", np.max),
            "J_B": sel(jmax, "B", np.max)}

def stable_partout(p, s_grid=np.linspace(2.5, 100, 60)):
    """Pire valeur du critère de stabilité de file sur toutes les densités (> 0 : stable partout)."""
    out = []
    for s in s_grid:
        _, fs, fv, fdv = derivees(p, s)
        out.append(fv**2 - 2 * fv * fdv - 2 * fs)
    return min(out)
