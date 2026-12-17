import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver
from task4 import LaxWendroff
from task5 import ViscousBurgersSolver, LW 




N_space = 250       # recommended range: 200 - 300
M = 1500            # recommended: >= 1000 time steps
T = 0.5

dx = 1.0 / N_space
x = np.linspace(0, 1 - dx, N_space)
y0 = 1.5 * np.exp(-80 * (x - 0.3)**2)   # smooth, high-amplitude periodic pulse

ivp = IVP(t0=0.0, T=T, y0=y0)

for d in [0.1, 0.01]:
    solver = ViscousBurgersSolver(ivp, M=M, d=d)
    tt, us = solver.integrate()

        # Append periodic boundary u(t, 1) = u(t, 0) for plotting
    U = us.T
    U_plot = np.vstack([U, U[0:1, :]])
    x_plot = np.append(x, 1.0)
    TT, XX = np.meshgrid(tt, x_plot)

        # 3D surface plot
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'])
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_zlabel('u(t, x)')
    ax.set_title(f"Viscous Burgers' Equation (d = {d}, N = {N_space}, M = {M})")
    plt.show()

        # 2D time-slice plot (clearly shows the wave front steepening)
    plt.figure()
    for idx in np.linspace(0, M, 6, dtype=int):
        plt.plot(x_plot, U_plot[:, idx], label=f"t = {tt[idx]:.2f}")
    plt.xlabel('x')
    plt.ylabel('u(t, x)')
    plt.title(f"Wave Steepening Snapshots (d = {d})")
    plt.legend()
    plt.grid(True)
    plt.show()