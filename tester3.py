from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver, CrankNicolson, DiffusionSolver, Con
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

#task 2.1

def run_task_2_1(N=69, M=1000, T=0.1):
    """Compute one example solution for Task 2.1."""
    g = lambda x: x * (1.0 - x)
    solver = DiffusionSolver(g, T, N, M)
    return solver.integrate_with_boundaries()



tt, xx, U = run_task_2_1()
TT, XX = np.meshgrid(tt, xx)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.plot_surface(TT, XX, U, cmap=plt.colormaps["viridis"])
ax.set_xlabel("t")
ax.set_ylabel("x")
#ax.view_init(90, 180, 0)
ax.set_zlabel("u(t, x)")
plt.show()