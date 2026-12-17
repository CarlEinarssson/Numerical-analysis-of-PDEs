import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver

#task 5.1
# u_tt = -(ut * ux + uxt * u) = -(-u * ux^2 - u * ux^2 - u^2 * uxx) = 2 * u * ux^2 + u^2 * uxx

# 5.2
# ux  = (U_{k+1} - U_{k-1}) / (2 * dx)
# uxx = (U_{k+1} - 2 * U_k + U_{k-1}) / dx^2
# U^{n+1} = U^n - dt * U^n * ux + 0.5 * dt^2 * (2 * U^n * ux^2 + (U^n)^2 * uxx)

#5.3
def LW(Un, dt, dx):

    U_left  = np.roll(Un, 1)    # U_{k-1}^n
    U_right = np.roll(Un, -1)   # U_{k+1}^n

    ux  = (U_right - U_left) / (2.0 * dx)
    uxx = (U_right - 2.0 * Un + U_left) / (dx**2)

    U_next = Un - dt * Un * ux + 0.5 * (dt**2) * (2.0 * Un * (ux**2) + (Un**2) * uxx)

    return U_next


class ViscousBurgersSolver(Solver):
    def __init__(self, ivp, M, d):
        super().__init__(ivp, N=M, tol=None, adaptive=False)
        self.d = d

        N_space = len(ivp.y0)
        self.dx = 1.0 / N_space

        T_dx = (-2.0 * np.eye(N_space)
                + np.eye(N_space, k=1)
                + np.eye(N_space, k=-1))
        T_dx[0, -1] = 1.0   
        T_dx[-1, 0] = 1.0   
        T_dx /= self.dx**2

        I = np.eye(N_space)
        dt = self.h
        self.RHS_mat = I + (self.d * dt / 2.0) * T_dx
        LHS = I - (self.d * dt / 2.0) * T_dx
        self.lu, self.piv = sp.linalg.lu_factor(LHS)

    def step(self, tn, un):
        u_lw = LW(un, self.h, self.dx)
        rhs = self.RHS_mat @ u_lw
        return sp.linalg.lu_solve((self.lu, self.piv), rhs)