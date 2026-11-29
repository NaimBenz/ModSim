"""Criteres d'évaluation des stratégies (Section 3.2)
Toutes les fonctions prennet le dictionnaire renvoyé par simulate()."""

import numpy as np
from circuit_template import B_MAX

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