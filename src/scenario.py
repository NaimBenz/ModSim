import numpy as np
from circuit_template import make_stadium, VEH_LENGTH,V_LIM, STRATEGIES, B_MAX
from criteres import flow, collision_stats, deceleration
from simulation import simulate , init_single_lane
from scipy.optimize import brentq


def s2(params : dict,N,circuit, seed = 0,algo : str ="rk4"):
    s0,v0 = init_single_lane(circuit,N,layout="random",seed=seed)
    return simulate(s0,v0,circuit,params,algo=algo)



def runS2(params : dict, n_seed= 20, t_w = 300,algo ="rk4"):
    circuit = make_stadium()

    N_MIN = 10
    # Nombre de voiture quand le circuit est saturé (saturation = gap entre les voiture 2m)
    N_MAX = int(np.floor(circuit.L/(VEH_LENGTH + 2)))
    # liste des nombres de voitures (on va simuler avec n entre 10 et le nombre de voiture à la saturation)
    N_values = list(range(N_MIN,N_MAX)) + [N_MAX] 

    crit = ("Q","C","D_99","E")
    #expect : moyenne des criteres
    #ic95 : interval de confiance 95%
    res = {c: {"ic95":[],"expect":[]} for c in crit}

    for N in N_values:

        for seed in range(n_seed):
            sim = s2(params,N,circuit,seed,algo)
            flow(sim,t_w)
            collision_stats(sim)["C"]
            deceleration(sim,t_w)["D_99"]




    return {}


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



def runs3(params : dict, algo : str = "rk4"):
    sim = s3(params,algo)

    return


def frainage_urgence(t,a):
    """Applique un frainage d'urgence sur la première voiture de la seconde 200 à 203"""
    if 200 -1e-9 <= t < 203 - 1e-9:
        a = a.copy()
        a[0] = -B_MAX
    return a









