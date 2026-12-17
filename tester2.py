from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver, CrankNicolson, DiffusionSolver
from Task3 import FMDddx, ConvDiffSolver
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

#task 3.3

def run_task_3_3(N=69, M=1000, T=0.1):
    """Compute one example solution for Task 3.3."""
    g = lambda x: x * (1.0 - x)
    solver = ConvDiffSolver(g, T, N, M, a=1.0, d=0.1)
    return solver.integrate_with_boundaries()



tt, xx, U = run_task_3_3()
TT, XX = np.meshgrid(tt, xx)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.plot_surface(TT, XX, U, cmap=plt.colormaps["viridis"])
ax.set_xlabel("t")
ax.set_ylabel("x")
#ax.view_init(90, 180, 0)
ax.set_zlabel("u(t, x)")
plt.show()


