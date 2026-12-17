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


#task 2.6

def g(x):
    return x * (1.0 - x)

def g_oscillatory(x):
    return np.sin(np.pi * x) + 0.2 * np.sin(40 * np.pi * x)

N = 40
T = 0.1

for initial_condition in (g, g_oscillatory):
    print(f"\nBegynnelsevillkor: {initial_condition.__name__}")

    for M in (1000, 320, 100, 20):
        for method in (DiffusionSolver, CrankNicolson):
            solver = method(initial_condition, T, N, M)
            _, _, U = solver.integrate_with_boundaries()

            r = solver.h / solver.dx**2
            norms = np.linalg.norm(U, axis=0)
            growth = norms.max() / norms[0]

            print(
                f"{method.__name__:16s} M={M:4d}  "
                f"dt/dx²={r:6.3f}  "
                f"max ||U(t)||₂ / ||U(0)||₂ = {growth:.3e}"
            )

            if method is CrankNicolson:
                assert growth <= 1.0 + 1e-12