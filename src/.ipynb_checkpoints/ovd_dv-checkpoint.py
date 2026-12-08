import numpy as np
from circuit_template import STRATEGIES, VEH_LENGTH, B_MAX

EPS = 1e-6


def equilibrium_values(L, N, p):
    v0 = p["v0"]
    hc = p["hc"]
    w = p["w"]
    s0 = p["s0"]

    # Ecart homogène
    b = L / N - VEH_LENGTH

    # Vitesse optimale à l'équilibre
    gap_eff = np.maximum(b - s0, 0.0)
    Vb = v0 / 2 * (np.tanh((gap_eff - hc) / w) + np.tanh(hc / w))

    # Preque null
    if Vb <= EPS:
        return b, 0.0, 0.0
    else:
        Vpb = v0 / (2 * w) * (1 - np.tanh((b - hc - s0) / w) ** 2)
    return b, Vb, Vpb


def build_jacobian(lam: float, V: float, Vp: float, a: float, N: int):
    if V <= EPS:
        raise ValueError("V(b) = 0 : embouteillage à l'arrêt, pas de linéarisation")

    alpha = (2 * a * Vp) / V
    beta = (-2 * a) / V - lam

    A_ss = np.zeros((N, N))  # Partie supérieure gauche de jacobienne
    A_sv = np.zeros((N, N))  # Partie superieur droite de jacobienne
    A_vs = np.zeros((N, N))  # Partie inférieure gauche de jacobienne
    A_vv = np.zeros((N, N))  # Partie inférieure droite de jacobienne

    for n in range(N):
        # Equation de l'écart
        A_sv[n, n] = -1
        A_sv[n, (n - 1) % N] = 1

        # Equation de la vitesse
        A_vs[n, n] = alpha
        A_vv[n, n] = beta
        A_vv[n, (n - 1) % N] = lam

    # Assemblage des quatres parties
    A = np.block([[A_ss, A_sv], [A_vs, A_vv]])

    return A


def ovd_dv(gap, v, dv, p):
    """Optimal velocity drag + dv"""
    a, v0, w, lam, s0, hc = (p["a"], p["v0"], p["w"], p["lam"], p["s0"], p["hc"])
    b_max = B_MAX

    # Où s0 est la distance que la voiture laisse à l'arret
    gap_eff = np.maximum(gap - s0, 0.0)
    V = v0 / 2 * (np.tanh((gap_eff - hc) / w) + np.tanh(hc / w))

    # Dans le cas de la division par 0, on remplace par 0
    accel_ratio = np.divide(
        v, V, out=np.zeros_like(np.asarray(v, dtype=float)), where=V > EPS
    )

    # Si la vitesse optimale est presque nulle et qu'on bouge encore, c'est un freinage d'urgence et on pile
    # Si on ne bouge pas, alors on accélère pas
    # Si la vitesse optimale n'est pas presque nulle, alors on utilise la formule ovd classique
    a_ovd = np.where(V > EPS, a * (1 - accel_ratio**2), np.where(v > EPS, -b_max, 0.0))

    accel_final = a_ovd + lam * dv
    # Limitation de l'accélération et du freinage
    accel_final = np.clip(accel_final, -b_max, a)

    return accel_final


STRATEGIES["ovd_dv"] = ovd_dv
# Pour les valeurs de a, v0, hc, w, j'ai mis lam = 1.4 car le graphique montre que
# la fonction est stable de 0.67 à 5 avec un lambda optimal en 4.5
# TODO: A tester plusieurs valeur de lambda pour le rapport

# Remarque: après avoir rajouter + np.tanh(hc/w), v0 est un peu plus petit dans ovd
OVD_DV = {
    "strat": "ovd_dv",
    "a": 3.0,
    "v0": 30.0,
    "hc": 15.0,
    "w": 10.0,
    "lam": 1.5,
    "s0": 2.0,
}
