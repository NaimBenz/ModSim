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


#---
#Outil de décélération nécessaire pour éviter la collision (DRAC)
#---

def drac(gap, dv, margin=0.0):
    """Décélération minimale [m/s^2] pour annuler la vitesse relative avant de toucher le leader, en supposant que le leader garde sa vitesse: drac = dv^2 / (2 * (gap-margin))
    Si dv < 0, on se rapproche, 0 sinon
    -> C'est laformule du MRUA v^2 = 2*a*d appliquée à la vitesse relative."""
    d = np.maximum(gap - margin, 0.1)  # évite la division par 0
    return np.where(dv < 0.0, dv**2 / (2.0 * d), 0.0)#un simple if planterai, car gap et dv sont des tableaux, donc on utilise np.where pour faire un if vectorisé

#---
# Stratégie "Chauffeur" : minimiser les freinages brusques
#Inspirée du profil en deux temps d'un chauffeur professionel (Horn et al., 2024)University of Leeds
# et de la structure de la saturation en tanh de l'enhanced IDM (Kesting, Treiber, Helbing, 2010)
#---
def chauffeur(gap, v, dv, p):
    """IDM + 3 corrections:
    1. lever le pied quand l'approche devient sérieuse ( palier -a_lift)
    2. comprimer le freinageautour de b_c (tanh)
    3. plancher d'urgence: freier au moins de DRAC quand le danger est grand"""

    a = idm(gap, v, dv, p) # point de départ: IDM

    #1. lever le pied (phase 1 du chauffeur)
    w = np.tanh(drac(gap, dv)/p["b_lift"]) #0 pas de danger, 1 danger imminent
    a = (1.0 - w) * a + w * np.minimum(a, -p["a_lift"]) #np.minimum c'est le comportement du pied levé, si l'idm veut freiner plus fort on le laisse faire

    #2. Freinage doux (phase 2 du chauffeur)
    a = np.where(a<0.0, -p["b_c"] * np.tanh(-a/p["b_c"]), a) #on ne touche pas aux accélérations positives, mais on comprime les freinages autour de b_c

    #3. plancher d'urgence (ajout de sécurité)
    d = drac(gap, dv, p["margin"]) #le plancher force un freinage d'au moins drac si le danger est grand, sans ceci le freinage serait plafonné à b_c
    return np.minimum(a, p["b_c"] * np.exp(-d / p["b_c"]) - d)

STRATEGIES["chauffeur"] = chauffeur

CHAUFFEUR = {"strat": "chauffeur",
            "a": 1.0,  # [m/s^2]
            #"b": 1.0,  # décélération d'anticipation de l'IDM[m/s^2] (<1.5 : on freine plus tôt)
            "b": .5, #d'après le banc d'essai, on freine plus tôt que l'IDM
            "v0": 30.0,  # [m/s]
            "s0": 2.0,  # [m]
            "T": 1.5, # [s]
            "delta": 4,  # [s]
            #phase1: lever le pied
            "a_lift": 0.5, # [m/s^2] combien on ralentit, c'est une décélération appliquée à la voiture
            "b_lift": 0.3, # [m/s^2] à partir de quand on lève le pied, c'est un seuil de sensibilité
            #phase2: freinage doux
            #"b_c": 1.5, # [m/s^2] freinage confortable maximale
            "b_c": 3.0, # [m/s^2] après les test sur le banc d'essai
            #"margin": 1.0} # [m] marge de sécurité pour le plancher d'urgence
            "margin": 2.0} # [m] d'après les tests sur le banc d'essai

#le fait de garder les meme parametres que l'IDM pour les parametres communs permet de comparer les deux stratégies avec les memes conditions initiales, et de voir l'effet des corrections du chauffeur sur le comportement du véhicule.

#---
#Stratégie de conduite serre: on aimerait que les véhicules se suivent de près, mais sans collision. On peut utiliser un IDM avec un temps inter-véhiculaire plus petit (T) et une distance minimale à l'arrêt plus petite (s0).
#---
def serre(gap, v, dv, p):
    """IDM serré + garde-fou: si la décélération nécessaire pour s'arrêter avant la distance de réaction (s0 + tau_r * v) dépasse le seuil, on freine au moins de DRAC"""
    a = idm(gap, v, dv, p)
    d = drac(gap, dv, p["s0"] + p["tau_r"] * v) #marge qui grandit avec la vitesse
    return np.where(d > p["seuil"], np.minimum(a, -d), a) #si le danger est grand, on freine au moins de DRAC, sinon on suit l'IDM

STRATEGIES["serre"] = serre
SERRE = {"strat": "serre",
         "a": 1.0,  # [m/s^2]}
         "b": 1.5,
         "v0":30.0,
         "s0": 1.0,
         "T": 0.8, # [s] temps inter-véhiculaire plus petit pour se suivre de près -> plus de débit
         "delta": 4,
         "tau_r": .5, # [m] marge de sécurité pour le plancher d'urgence
         "seuil": 1.0} # [m/s^2] seuil de danger pour freiner au moins de DRAC
