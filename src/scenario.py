import numpy as np
from circuit_template import make_stadium, VEH_LENGTH,V_LIM, STRATEGIES, B_MAX
import strategies
from simulation import simulate , init_single_lane
from scipy.optimize import brentq


def equilibre(L,N,l,params):
    """"retourne l'espacement entre les voitures et la vitesses des voitures à l'équilibre homogene
        s_e : float 
        v_e : float"""
    se = (L/N)-l
    ve = brentq(lambda v :STRATEGIES[params["strat"]](se,v,0,params),0.0,V_LIM,())

    return se,ve

def s3(params : dict,algo : str ="rk4"):
    circuit = make_stadium()
    N = 40

    se , ve = equilibre(circuit.L,N,VEH_LENGTH,params)
    s0, _ = init_single_lane(circuit, N, layout="uniform")
    v0 = np.full(N,ve)


    return simulate(s0,v0,circuit,params,algo=algo,perturbation=frainage_urgence)


def frainage_urgence(t,a):
    """Applique un frainage d'urgence sur la première voiture de la seconde 200 à 203"""
    if 200 -1e-9 <= t < 203 - 1e-9:
        a = a.copy()
        a[0] = -B_MAX
    return a









