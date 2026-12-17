from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver, CrankNicolson, DiffusionSolver, TrapezoidalRule
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt


def FMDddx(L, BCleft, BCright, N = 100):    

    if isinstance(BCleft, Dirichlet) and isinstance(BCright, Neumann):
        #om vi har blandade randvilkor byter vi till en grid som passar neuman
        dx = L / N
        grid = np.linspace(0, L, N + 1)[1:]
    else:
        dx = L / (N + 1)
        grid = np.linspace(0, L, N + 2)[1:-1]

    BCcorr = np.zeros(N)
    
    c = np.zeros(N)
    if N > 1:
        c[1] = -1  # Första kolumnen: koefficienten för u[j - 1]
    A = sp.linalg.toeplitz(c, -c) / (2 * dx)
    
    if isinstance(BCleft, Dirichlet):
        BCcorr[0] = BCleft.value / dx
    elif isinstance(BCleft, Neumann):
        A[0, 0] = -1 / dx
        A[0, 1] = 1 / dx
        BCcorr[0] = -BCleft.value
    
    if isinstance(BCright, Dirichlet):
        BCcorr[-1] = -BCright.value / dx
    elif isinstance(BCright, Neumann):
        A[-1, -1] = -1 / dx
        A[-1, -2] = 1 / dx
        BCcorr[-1] = BCright.value
        
    return dx, grid, A, BCcorr


class ConvDiffSolver(TrapezoidalRule):
    def __init__(self, g, T, N, M, a, d):
        left = Dirichlet(0.0)
        right = Dirichlet(0.0)

        dx, x, D2, bc2 = FDMd2dx2(1.0, left, right, N)
        _, _, D1, bc1 = FMDddx(1.0, left, right, N)

        A = d * D2 - a * D1
        bc_correction = d * bc2 - a * bc1

        ivp = DiffusionIVP(T, g(x), A, bc_correction)
        super().__init__(ivp, M)

        self.dx = dx
        self.x_interior = x

    def step(self, tn, un):
        h = self.h
        A = self.ivp.A
        I = np.eye(len(un))

        lhs = I - (h / 2) * A
        rhs = (I + (h / 2) * A) @ un + h * self.ivp.bc_correction

        return np.linalg.solve(lhs, rhs)

    def integrate_with_boundaries(self):
        t, interior_values = self.integrate()
        x = np.concatenate(([0.0], self.x_interior, [1.0]))
        U = np.zeros((len(x), len(t)))
        U[1:-1, :] = interior_values.T
        return t, x, U
