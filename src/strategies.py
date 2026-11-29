"""Stratégies de conduite f(gap, v, dv) du projet.
Chaque stratégie est une focntion qui renvoie l'accélération voulue par le conducteur.
Elles sont stockées dans le dictionnaire STRATEGIES.
Convention de l'énoncé: dv = v_leader - v (dv < 0 uand on se rapproche)"""

import numpy as np
from circuit_template import STRATEGIES

#---
#Référence : Itelligent Driver Model (Treiber, Hennecke, Helbing, 2000)
#---

def idm(gap, v, dv, p):
    """Intelligent Driver Model
    Treiber utilise dv = v - v_leader, mais on utilise dv = v_leader - v, donc le signe est inversé."""
    a = p["a"]  # accélération maximale
    b = p["b"]  # décélération confortable
    v0 = p["v0"]  # vitesse désirée
    s0 = p["s0"]  # distance minimale à l'arrêt
    T = p["T"] # temps inter-véhiculaire désiré
    delta = p["delta"]  # exposant d'accélération

    #s*, distance dynamique désirée entre le véhicule et celui de devant
    s_star = s0 + np.maximum(0.0, v * T - (v * dv) / (2 * np.sqrt(a * b)))
    gap = np.maximum(gap, 0.1)  # évite la division par 0
    return a * (1.0 - (v / v0)**delta - (s_star / gap) ** 2)

STRATEGIES["idm"] = idm

IDM = {"strat": "idm",
       "a": 1.0,  # [m/s^2]
       "b": 1.5,  # [m/s^2]
       "v0": 30.0,  # [m/s]
       "s0": 2.0,  # [m]
       "T": 1.5, # [s]
       "delta": 4}  # [s]
