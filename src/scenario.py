import numpy as np
from circuit_template import make_circle, make_stadium, VEH_LENGTH,V_LIM, STRATEGIES, B_MAX
from criteres import (flow, collision_stats, deceleration, mean_equilibrium_distance, equilibrium_distance, time_index,convergence_time)
from simulation import simulate , init_single_lane
from scipy.optimize import brentq
from scipy.stats import t as student_t



def s1(params : dict,N,circuit, seed = 0,algo : str ="rk4",dt=0.1):
    s0,v0 = init_single_lane(circuit,N,layout="uniform",seed=seed , jitter=1.0)
    return simulate(s0,v0,circuit,params,algo=algo,dt=dt)

def runS1(params : dict, seeds=range(20), t_w = 300, algo="rk4",dt=0.1):
    """ Lance autant de scenario N° 1 que de nombre de <seed> en utilisant la methode d'intégration <algo>
    """
    circuit = make_circle(230)
    N = 22
    n_seed = len(seeds)


    crit = ("Q","C","dv_moy","dv_max","D_99","frac_sat","D_max","E")
    res = {c:{} for c in crit}
    # On utilise une loi de student car n est petit
    t_crit = student_t.ppf(0.975, df=n_seed - 1) if n_seed > 1 else 0.0  


    temp = {c:np.empty(n_seed) for c in crit}
    for i, seed in enumerate(seeds):
        sim = s1(params,N,circuit,seed,algo,dt)
        temp["Q"][i] = flow(sim,t_w)
        col = collision_stats(sim)
        temp["C"][i] = col["C"]
        temp["dv_moy"][i] = col["dv_moy"]
        temp["dv_max"][i] = col["dv_max"]
        dec = deceleration(sim,t_w)
        temp["D_99"][i] = dec["D_99"]
        temp["D_max"][i] = dec["D_max"]
        temp["frac_sat"][i] = dec["frac_sat"]
        t , E = equilibrium_distance(sim)
        temp["E"][i] = mean_equilibrium_distance(t,E,t_w)



    for c in crit:
        # on évite de prendre en compte les simmulation où il n'y a pas de collision pour dv_moy et dv_max 
        # par exemple pour éviter que sa fausse la moyenne des vitesses relative à l'impacte (car dv_moy sera = 0 dans es cas) 
        if c == "dv_moy" or c == "dv_max":
            # on fais une liste de tous les dv_moy ou dv_max des simulations qui ont au moins une collision
            vals = temp[c][temp["C"] > 0] 
            res[c]["expect"] = vals.mean() if len(vals) > 0 else 0.0
            std = vals.std(ddof=1) if len(vals) > 1 else 0.0
            t_c = student_t.ppf(0.975, df=len(vals) - 1) if len(vals) > 1 else 0.0
            res[c]["ic95"] = t_c * std / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        else:
            res[c]["expect"] = temp[c].mean()
            std = temp[c].std(ddof=1) if n_seed > 1 else 0.0
            res[c]["ic95"] = t_crit * std / np.sqrt(n_seed)

    return {"L": circuit.L, **res}





def s2(params : dict,N,circuit, seed = 0,algo : str ="rk4",dt=0.1):
    s0,v0 = init_single_lane(circuit,N,layout="random",seed=seed)
    return simulate(s0,v0,circuit,params,algo=algo,dt=dt)



def runS2(params : dict, seeds=range(20), t_w = 300,algo ="rk4",dt=0.1):
    circuit = make_stadium()
    n_seed = len(seeds)

    N_MIN = 10
    # Nombre de voiture quand le circuit est saturé (saturation = gap entre les voiture 2m)
    N_MAX = int(np.floor(circuit.L/(VEH_LENGTH + 2)))
    # liste des nombres de voitures (on va simuler avec n entre 10 et le nombre de voiture à la saturation)
    STEP = 10
    N_values = list(range(N_MIN,N_MAX,STEP)) + [N_MAX] 

    crit = ("Q","C","D_99","E")
    #expect : moyenne des criteres
    #ic95 : interval de confiance 95%
    res = {c: {"ic95":[],"expect":[]} for c in crit}
    # On utilise une loi de student car n est petit
    t_crit = student_t.ppf(0.975, df=n_seed - 1) if n_seed > 1 else 0.0 

    for N in N_values:
        temp = {c:np.empty(n_seed)for c in crit}
        for i , seed in enumerate(seeds):
            sim = s2(params,N,circuit,seed,algo,dt=dt)
            temp["Q"][i] = flow(sim,t_w) #Q
            temp["C"][i] = collision_stats(sim)["C"] #C
            temp["D_99"][i] = deceleration(sim,t_w)["D_99"] #D_99
            t,E = equilibrium_distance(sim)
            temp["E"][i] = mean_equilibrium_distance(t,E,t_w) # E barre

        for c in crit:
            # on fait la moyenne pour chaque critere sur les 20 itération et on insert la moyenne dans la liste
            res[c]["expect"].append(temp[c].mean()) 
            std = temp[c].std(ddof=1) if n_seed > 1 else 0.0
            res[c]["ic95"].append(t_crit * std / np.sqrt(n_seed))


    # On transforme les liste python en liste numPy
    for c in crit:
        res[c]["expect"] = np.array(res[c]["expect"])
        res[c]["ic95"] = np.array(res[c]["ic95"])


    return {"N": np.array(N_values), "L": circuit.L, **res}


def equilibre(L,N,l,params):
    """retourne l'espacement entre les voitures et la vitesses des voitures à l'équilibre homogene
        s_e : float 
        v_e : float"""
    se = (L/N)-l
    #ve = brentq(lambda v :STRATEGIES[params["strat"]](se,v,0,params),0.0,V_LIM,()) #rappel : brentq cherche la racine entre les 2 bornes
    f = lambda v : STRATEGIES[params["strat"]](se,v,0,params)
    if f(0.0) <= 0.0:
        return se,0.0
    return se, brentq(f, 0.0, V_LIM)

def s3(params : dict,algo : str ="rk4",dt=0.1):
    circuit = make_stadium()
    N = 40

    se , ve = equilibre(circuit.L,N,VEH_LENGTH,params)
    s0, _ = init_single_lane(circuit, N, layout="uniform")
    v0 = np.full(N,ve)


    return simulate(s0,v0,circuit,params,algo=algo,perturbation=frainage_urgence,dt=dt)



def runS3(params: dict, t_w=200.0, t_fin_frein=203.0, eps_values=(0.1, 0.05, 0.01), algo: str = "rk4",dt=0.1):
    sim = s3(params, algo,dt=dt)
    col = collision_stats(sim)
    dec = deceleration(sim, t_w)
    Q = flow(sim, t_w)

    # Décélération max issue de la stratégie seule (sans le freinage imposé à la voiture 0 sur [200, 203[)
    k0 = time_index(sim, t_w)
    k1 = time_index(sim, t_fin_frein)
    a_no_break = sim["a"][k0:].copy()
    # on met une acceleration nulle sur la partie où on freine pour pas que ce soit pris en compte
    a_no_break[:k1 - k0, 0] = 0.0 
    D_no_break = np.maximum(0.0, -a_no_break).max()

    # Distance à l'équilibre et durée de retour à l'équilibre après t = 203 s
    t, E = equilibrium_distance(sim)
    E_moy = mean_equilibrium_distance(t, E, t_w)
    t_retour = {
        eps: convergence_time(t, E, eps, t_start=t_fin_frein - 1e-9) - t_fin_frein
        for eps in eps_values
    }

    return {
        "Q": Q,
        "C": col["C"],
        "dv_moy": col["dv_moy"],
        "dv_max": col["dv_max"],
        "D_max": dec["D_max"],
        "D_max_no_break": D_no_break,
        "D_99": dec["D_99"],
        "frac_sat": dec["frac_sat"],
        "E": E_moy,
        "t_retour": t_retour,
    }


def frainage_urgence(t,a):
    """Applique un frainage d'urgence sur la première voiture de la seconde 200 à 203"""
    if 200 -1e-9 <= t < 203 - 1e-9:
        a = a.copy()
        a[0] = -B_MAX
    return a









