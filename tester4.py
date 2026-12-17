import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from Task2 import FDMd2dx2, Solver, BC, Dirichlet, Neumann, ExplicitEuler, IVP, DiffusionIVP, DiffusionSolver
from task4 import LaxWendroff
import numpy as np
import matplotlib.pyplot as plt

def plot_solution(tt, x, us, title ):
    """Transposes us, appends u(t, 1) = u(t, 0), and creates a 3D surface plot."""
    U = us.T                                # shape (N_space, M+1)
    U_plot = np.vstack([U, U[0:1, :]])      # append periodic boundary x = 1
    x_plot = np.append(x, 1.0)
    TT, XX = np.meshgrid(tt, x_plot)

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U_plot, cmap=plt.colormaps['viridis'],
                rcount=U_plot.shape[0], ccount=U_plot.shape[1])    
    #ax.view_init(90, 180, 0)            # top-down view (time pointing up)
    ax.set_xlabel('t')
    ax.set_ylabel('x')
    ax.set_zlabel('u(t, x)')
    ax.set_title(title)
    plt.show()

def rms_norm(us):
    """Computes the RMS (L2) norm at each time step BEFORE appending x = 1."""
    # us has shape (M+1, N_space), so axis=1 averages over space
    return np.sqrt(np.mean(us**2, axis=1))



N_space = 100
dx = 1.0 / N_space
x = np.linspace(0, 1 - dx, N_space)
y0 = np.exp(-100 * (x - 0.5)**2)

T_44 = 5.5       # With |a| = 1, pulse crosses boundary at t = 0.5, 1.5, 2.5, 3.5, 4.5
M_44 = 550       # dt = 0.01 -> CFL = |a| * dt / dx = 1.0

for a in [1.0, -1.0]:
    ivp = IVP(t0=0.0, T=T_44, y0=y0)
    solver = LaxWendroff(ivp, M=M_44, a=a)
    tt, us = solver.integrate()
    plot_solution(tt, x, us, title=f'Task 4.4: Advection (a = {a}, CFL = 1.0)')


# =============================================================================
# Task 4.5: Compare CFL = 1.0 vs CFL = 0.9 and plot RMS norm over t in [0, 5]
# =============================================================================
# Using N_space = 90 makes M an exact integer for both CFL = 1.0 and CFL = 0.9
N_space = 90
dx = 1.0 / N_space
x = np.linspace(0, 1 - dx, N_space)
y0 = np.exp(-100 * (x - 0.5)**2)

a = 1.0
T_45 = 5.0
ivp = IVP(t0=0.0, T=T_45, y0=y0)

# CFL = 1.0  -> dt = dx = 1/90      -> M = 5 / (1/90) = 450
solver_cfl1 = LaxWendroff(ivp, M=450, a=a)
tt_1, us_1 = solver_cfl1.integrate()

# CFL = 0.9  -> dt = 0.9 * dx = 0.01 -> M = 5 / 0.01 = 500
solver_cfl09 = LaxWendroff(ivp, M=500, a=a)
tt_09, us_09 = solver_cfl09.integrate()

# 1. 3D plots of the two CFL numbers
plot_solution(tt_1, x, us_1, title='Task 4.5: Lax-Wendroff (CFL = 1.0)')
plot_solution(tt_09, x, us_09, title='Task 4.5: Lax-Wendroff (CFL = 0.9)')

# 2. RMS (L2) norm vs time
plt.figure()
plt.plot(tt_1, rms_norm(us_1), label='CFL = 1.0', linewidth=2)
plt.plot(tt_09, rms_norm(us_09), label='CFL = 0.9', linewidth=2)
plt.xlabel('t')
plt.ylabel('RMS norm ||U(t)||_2')
plt.title('Task 4.5: RMS Norm vs. Time for Lax-Wendroff')
plt.legend()
plt.grid(True)
plt.show()