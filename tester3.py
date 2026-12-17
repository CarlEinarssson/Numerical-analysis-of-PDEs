from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver, CrankNicolson, DiffusionSolver
from Task3 import FMDddx, ConvDiffSolver
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt


#task 3.3 & 3.4
g = lambda x: np.exp(-100 * (x - 0.5)**2)
ad = [(1.0, 0.1), (5.0, 0.5), (10.0, 1.0), (1.0, -0.1), (10.0, 0.0)]
N = 100
M = 1000
T = 0.1

for (a, d) in ad:
    solver = ConvDiffSolver(g, T, N, M, a=a, d=d)
    tt, xx, U = solver.integrate_with_boundaries()
    TT, XX = np.meshgrid(tt, xx)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps["viridis"])
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    #ax.view_init(45, 225, 0)
    ax.set_zlabel("u(t, x)")
    ax.set_title(
        f"Convection-Diffusion Solution (a = {a:.1f}, d = {d:.1f})"
    )
    plt.show()
    r = solver.h / solver.dx**2
    norms = np.linalg.norm(U, axis=0)
    growth = norms.max() / norms[0]

    print(
        f"ConvDiffSolver: a, d = {a:.1f}, {d:.1f}  "
        f"dt/dx²={r:6.3f}  "
        f"max ||U(t)||₂ / ||U(0)||₂ = {growth:.3e}"
    )
