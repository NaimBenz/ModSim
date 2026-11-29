import numpy as np
from circuit_template import make_stadium, VEH_LENGTH,V_LIM
from strategies import idm
from simulation import simulate
from scipy.optimize import brentq


def equilibre(f,L,N,l,p):
    se = (L/N)-l


    ve = brentq(lambda v :f(se,v,),0.0,V_LIM,())

    return se,ve

def s3(strategie :str, algo: str):
    circuit = make_stadium()
    N = 40
    L = circuit.L
    l = VEH_LENGTH
    p = "?"
    se , ve = equilibre(strategie,L,N,l,p)
    v0 = np.empty((1,N))
    s0 = np.arange(N)*se


    simulate(s0,v0,circuit,p,algo=algo)









