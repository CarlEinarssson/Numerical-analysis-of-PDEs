import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver
from task4 import LaxWendroff



# 1. Spatial grid (N points, excluding x = 1)
N_space = 100
dx = 1.0 / N_space
x = np.linspace(0, 1 - dx, N_space)
y0 = np.exp(-100 * (x - 0.5)**2)

# 2. Set up IVP and solve (T = 5.5 with |a| = 1 crosses the boundary >= 5 times)
a = 1.0          # try both a = 1.0 and a = -1.0 for Task 4.4
T = 5.5
M = 550          # dt = 0.01 -> CFL = |a| * dt / dx = 1.0

ivp = IVP(t0=0.0, T=T, y0=y0)
solver = LaxWendroff(ivp, M=M, a=a)
tt, us = solver.integrate()

# 3. Transpose and append the periodic boundary u(t, 1) = u(t, 0) for plotting
U = us.T
U_plot = np.vstack([U, U[0:1, :]])
x_plot = np.append(x, 1.0)
TT, XX = np.meshgrid(tt, x_plot)

# 4. 3D surface plot
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
ax.set_xlabel('t')
ax.set_ylabel('x')
ax.set_zlabel('u(t, x)')
ax.set_title(f'Lax-Wendroff Advection (a={a}, CFL={abs(a)*(T/M)/dx:.2f})')
plt.show()
