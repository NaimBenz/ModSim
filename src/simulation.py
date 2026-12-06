"""Initialisation d'une file de véhicules et boucle de simulation."""

import numpy as np
import strategies
from circuit_template import VEH_LENGTH, STRATEGIES, place_vehicles, step, gaps


def init_single_lane(circuit, N, layout="uniform", seed=0, jitter=0.0):
    """Positions et vitesses initiales de N véhicules sur une file, on utilise place_vehicles et on garde que la voie 0 et le sens +1.
    Les positions sont triées par ordre décroissant, et on peut ajouter un jitter aléatoire pour éviter les positions parfaitement uniformes."""
    veh = place_vehicles(circuit, N, layout=layout, seed=seed)
    keep = (veh["direction"] == 1) & (veh["lane"]==0)
    s = np.sort(veh["s"][keep])[::-1].copy()
    if jitter > 0:
        rng = np.random.default_rng(seed)
        s += rng.uniform(-jitter, jitter, N)
    v = np.zeros_like(s) 
    if np.any(gaps(s, circuit.L) < 0):
        raise ValueError("Etat initial invalide: des véhicules se chevauchent")
    return s, v


def simulate(s0, v0, circuit, params, t_end=600.0, dt=0.1, algo="rk4",perturbation = None):
    """Simule de t=0 à t_end et enregistre tout l'hisorique.
    Renvoie un dictionnaire:
    - t: vecteur des temps
    - s: positions des véhicules 
    - v: vitesses des véhicules
    - a: accélérations des véhicules
    - collisions: liste de (instant, indice du suiveur, vitesse d'impact)
    - L: longueur du circuit
    - dt: pas de temps utilisé"""

    K = int(round(t_end / dt)) #donne le nombre de pas
    N = len(s0)
    S = np.empty((K+1, N))# positions: nbr de pas + 1 x nbr de véhicules
    V = np.empty((K+1, N))# idem
    A = np.empty((K, N))# accélérations: nbr de pas x nbr de véhicules

    S[0], V[0] = s0, v0
    collisions = []
    s, v = np.array(s0, float,copy=True), np.array(v0, float,copy=True) #copies de l'état initial pour ne pas modifier les entrées

    for k in range(K):
        s, v, a, impacts = step(s, v, dt, circuit, params,k*dt,perturbation ,algo)
        S[k+1], V[k+1], A[k] = s, v, a #historique complet
        for n, dv in impacts:
            collisions.append(((k+1)*dt, n, dv))
    
    return {"t": np.arange(K+1)*dt, "s": S, "v": V, "a": A, "collisions": collisions, "L": circuit.L, "dt": dt}



