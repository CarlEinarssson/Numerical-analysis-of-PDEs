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
    def __init__(self, ivp, N):
        super().__init__(ivp, N)

    def step(self, tn, un):
        return un + self.h * self.ivp.f(tn, un)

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