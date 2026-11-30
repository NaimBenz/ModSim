"""Criteres d'évaluation des stratégies (Section 3.2)
Toutes les fonctions prennet le dictionnaire renvoyé par simulate()."""

import numpy as np
from circuit_template import A_MAX, B_MAX, VEH_LENGTH

def time_index(sim,t):
    """Numéro de la ligne de l'historique correspondant à l'instant t"""
    return int(round(t / sim["dt"]))

def flow(sim, t_w):
    """Débit Q[veh/h] = 3600 / (L (t_e - t_w)) * somme des distances parcourues"""
    k = time_index(sim, t_w)
    distance = sim["s"][-1] - sim["s"][k]
    duration = sim["t"][-1] - sim["t"][k]
    return 3600.0 * distance.sum() / (sim["L"] * duration)

def collision_stats(sim):
    """Nombre de collisions C et vitesse relative à l'impact"""
    speeds = np.array([dv for (_, _, dv) in sim["collisions"]])
    return {"C": len(speeds),
            "dv_moy": speeds.mean() if len(speeds) > 0 else 0.0,
            "dv_max": speeds.max() if len(speeds) > 0 else 0.0}

def deceleration(sim, t_w):

    a = sim["a"][time_index(sim, t_w):]#fenetre de mesure
    dec = np.maximum(0.0, -a)
    return {"D_max": dec.max(),
            "D_99": np.percentile(dec, 99),
            "frac_sat": np.mean(a <= -B_MAX+1e-6)}

#Distance à l'équilibre E(t) et temps de convergence t_eps

def gap_history(sim):
    """Gaps de tous les véhicules à tous les instants"""
    S = sim["s"]
    S_leader = np.roll(S, 1, axis=1)# colonne n = position du véhivule n-1
    S_leader[:, 0] += sim["L"] #fermeture de l'anneau
    return S_leader - S - VEH_LENGTH

def equilibrium_distance(sim):
    """E(t): l'écart normalisé à l'éuilibre homogène.
    L'accélération A[K] est celle appliquée entre t_k et t_k+1: on l'associe à t_k+1 pour l'évaluation de l'équilibre.
    E est donc calculé aux instants t_1 à tK"""

    N = sim["s"].shape[1] #nombre de véhicules
    s_e = sim["L"] / N - VEH_LENGTH #gap à l'équilibre
    gap = gap_history(sim)[1:]
    v = sim["v"][1:]
    a = sim["a"]
    v_mean = v.mean(axis=1, keepdims=True) #vitesse moyenne à chaque instant

    term_gap = ((gap - s_e) / s_e) ** 2
    term_speed = ((v - v_mean) / np.maximum(v_mean, 1.0)) ** 2
    term_acc = (a / A_MAX) ** 2
    E = np.sqrt(np.mean(term_gap + term_speed + term_acc, axis=1)) #une valeur E par instant
    return sim["t"][1:], E

def mean_equilibrium_distance(t, E, t_w):
    """Moyenne de E(t) sur la fenetre de mesure [t_w à t_end]"""
    return E[t >= t_w].mean() # garde uniquement les instants supérieurs à t_w et fait la moyenne

def convergence_time(t, E, eps, t_start=0.0):
    """Premier instant à partir duquel E restte < eps jusqu'a la fin.
    t_start, on regarde qu'a partir de cet instant
    Renvoie np.inf si E encore <= eps au dernier instant -> pas de convergence"""

    window = (t >= t_start)#aussi une condition sur eps ?
    t, E = t[window], E[window]
    above = np.flatnonzero(E >= eps) # tous les indices où E >= eps
    if len(above) == 0:
        return t[0] # E < eps dès le début de la fenêtre
    if above[-1] == len(E) - 1:
        return np.inf #encore au dessus de eps à la fin de la fenêtre
    return t[above[-1] + 1] #premier instant après le dernier au dessus de eps
