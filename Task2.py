import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class IVP:
    def __init__(self, t0, T, y0):
        self.t0 = t0
        self.T = T
        self.y0 = np.array(y0, dtype=float)

    def f(self, t, y):
        raise NotImplementedError()

class Solver:
    def __init__(self, ivp, N, tol, adaptive):
        self.tol = tol
        self.ivp = ivp
        self.N = N
        self.grid = np.linspace(ivp.t0, ivp.T, N + 1)
        self.h = (ivp.T - ivp.t0) / N
        self.u = self.ivp.y0.copy()
        self.us = None
        self.adaptive = adaptive

    def step(self, tn, un):
        raise NotImplementedError()

    def newstep(self):
        if self.errestold == None:
            self.errestold = self.tol
        hn = self.h * ((self.tol / self.errest) ** (2/(3 *self.k))) * ((self.tol / self.errestold) ** (-1/(3 * self.k)))
        self.errestold = self.errest
        return hn

    def integrate(self):
        if self.adaptive == True:
            t = self.ivp.t0
            self.grid = [t]
            self.u = self.ivp.y0.copy()
            self.us = [self.u.copy()]
            h0 = ((np.abs(self.ivp.T - self.ivp.t0)*(self.tol**(1/self.k)))/(100*(1 + sp.linalg.norm(self.ivp.f(self.ivp.t0, self.ivp.y0)))))
            self.h = h0
            while t < self.ivp.T:
                if t + self.h > self.ivp.T:
                    self.h = self.ivp.T - t
                self.u = self.step(t, self.u)
                t = t + self.h
                self.grid.append(t)
                self.us.append(self.u.copy())
                if t < self.ivp.T:
                    self.h = self.newstep()

            self.grid = np.array(self.grid)
            self.us = np.array(self.us)
            return self.grid, self.us

        else:
            self.us = np.zeros((self.N + 1, len(self.ivp.y0)))
            self.us[0] = self.ivp.y0
            self.u = self.ivp.y0.copy()
            for i in range(self.N):
                self.u = self.step(self.grid[i], self.u)
                self.us[i + 1] = self.u
            return self.grid, self.us


class ExplicitEuler(Solver):
    def __init__(self, ivp, N, tol=None, adaptive=False):
        super().__init__(ivp, N, tol, adaptive)

    def step(self, tn, un):
        return un + self.h * self.ivp.f(tn, un)
    
class TrapezoidalRule(Solver):
    def __init__(self, ivp, N):
        super().__init__(ivp, N, tol=None, adaptive=False)

        I = np.eye(len(ivp.y0))
        self.lu = sp.linalg.lu_factor(I - 0.5 * self.h * ivp.A)

    def step(self, tn, un):
        rhs = self.h * self.ivp.f(tn, un)
        delta_u = sp.linalg.lu_solve(self.lu, rhs)
        return un + delta_u

class DiffusionIVP(IVP):
    """Method-of-lines system U'(t) = A U(t) + b."""

    def __init__(self, T, y0, A, bc_correction):
        super().__init__(0.0, T, y0)
        self.A = A
        self.bc_correction = bc_correction

    def f(self, t, y):
        return self.A @ y + self.bc_correction

class BC(object):
    def __init__ (self, value):
        self.value = value

class Dirichlet(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Neumann(BC):
    def __init__(self, value):
        BC.__init__(self, value)


def FDMd2dx2(L, BCleft, BCright, N = 100):    

    if isinstance(BCleft, Dirichlet) and isinstance(BCright, Neumann):
        #om vi har blandade randvilkor byter vi till en grid som passar neuman
        dx = L / N
        grid = np.linspace(0, L, N + 1)[1:]
    else:
        dx = L / (N + 1)
        grid = np.linspace(0, L, N + 2)[1:-1]

    BCcorr = np.zeros(N)
    
    c = np.zeros(N)
    c[0] = -2
    if N > 1:
        c[1] = 1
    A = sp.linalg.toeplitz(c, c) / dx**2
    
    if isinstance(BCleft, Dirichlet):
        BCcorr[0] = BCleft.value / dx**2
    elif isinstance(BCleft, Neumann):
        A[0, 0] = -2 / dx**2
        A[0, 1] = 2 / dx**2
        BCcorr[0] = -2 * BCleft.value / dx
    
    if isinstance(BCright, Dirichlet):
        BCcorr[-1] = BCright.value / dx**2
    elif isinstance(BCright, Neumann):
        A[-1, -1] = -2 / dx**2
        A[-1, -2] = 2 / dx**2
        BCcorr[-1] = 2 * BCright.value / dx
        
    return dx, grid, A, BCcorr


class DiffusionSolver(ExplicitEuler):

    def __init__(self, g, T, N, M):
        dx, x, A, bc_correction = FDMd2dx2(
            1.0, Dirichlet(0.0), Dirichlet(0.0), N
        )
        y0 = np.asarray(g(x), dtype=float)
        if y0.shape != x.shape:
            raise ValueError("g(x) must return one value per spatial grid point")

        super().__init__(DiffusionIVP(T, y0, A, bc_correction), M)
        self.dx = dx
        self.x_interior = x
        self.A = A

    def integrate_with_boundaries(self):
        """Return t, x and U, with U[j, i] approximating u(t[i], x[j])."""
        t, interior_values = self.integrate()
        x = np.concatenate(([0.0], self.x_interior, [1.0]))
        U = np.zeros((len(x), len(t)))
        U[1:-1, :] = interior_values.T
        return t, x, U

class CrankNicolson(TrapezoidalRule):
    def __init__(self, g, T, N, M):
        dx, x, A, bc_correction = FDMd2dx2(
            1.0, Dirichlet(0.0), Dirichlet(0.0), N
        )
        super().__init__(DiffusionIVP(T, g(x), A, bc_correction), M)
        self.dx = dx
        self.x_interior = x

    def integrate_with_boundaries(self):
        t, interior_values = self.integrate()
        x = np.concatenate(([0.0], self.x_interior, [1.0]))
        U = np.zeros((len(x), len(t)))
        U[1:-1, :] = interior_values.T
        return t, x, U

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