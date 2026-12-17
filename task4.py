import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver



class LaxWendroff(Solver):
    def __init__(self, ivp, M, a):
        super().__init__(ivp, N=M, tol=None, adaptive=False)
        
        self.a = a
        self.N_space = len(ivp.y0)
        self.dx = 1.0 / self.N_space
        
        amu = self.a * (self.h / self.dx)
        self.c_left   =  0.5 * amu * (1 + amu)
        self.c_center =  1.0 - amu**2
        self.c_right  = -0.5 * amu * (1 - amu)

    def step(self, tn, un):
        u_left  = np.roll(un, 1)    
        u_right = np.roll(un, -1)   
        return self.c_left * u_left + self.c_center * un + self.c_right * u_right