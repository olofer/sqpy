#
# Demo: steady nonlinear heat conduction in a plate with a thermostat, solved by
# sparse Gauss-Newton (gaussnewton.solveSparse).
#
#   python3 demo-gaussnewton.py                    (N = 150, timing on, PNG to '.')
#   python3 demo-gaussnewton.py --n 60 --no-timing
#   python3 demo-gaussnewton.py --n 150 --show
#
# PHYSICAL MODEL (nondimensional, ambient temperature = 1)
#   Unit square plate, N x N finite-volume cells, grid spacing h = 1/N.
#   Temperature-dependent conductivity k(T) = 1 + beta (T - 1).
#   Distributed heat sources q(x, y): Gaussian hot spots scaled by a power P.
#   Bottom and top edges radiate to a sink at temperature Ts: eps (T^4 - Ts^4).
#   Left and right edges are insulated.
#   Thermostat: the mean plate temperature is held at Tset by adjusting Ts.
#
# Balance of each cell c (one residual per cell):
#   sum over neighbours nb of k_face (T_nb - T_c) + h^2 q_c - h eps (T_c^4 - Ts^4) = 0
#   where the last term only applies to cells on the radiating edges.
#
# NONLINEAR SYSTEM
#   Unknowns x = (T_1, ..., T_{N^2}, Ts), so N^2 + 1 of them.
#   Residual r(x) = the N^2 cell balances. The thermostat adds the linear
#   equality constraint mean(T) = Tset. The Jacobian is sparse (5-point stencil
#   plus one column for the sink temperature). The augmented system is square
#   and nonsingular at equilibrium.
#
# METHOD AND ITS SUITABILITY
#   solveSparse minimizes 0.5 |r(x)|^2 subject to C x = d, using Gauss-Newton with
#   a line search and a KKT step. For a square system with a nonsingular Jacobian,
#   the Gauss-Newton step is identical to the Newton step, so local convergence is
#   quadratic. The line search and the power ramp make starting from ambient
#   temperature robust, even though the radiation term (T^4) is strongly nonlinear.
#
#   This is a valid choice for this problem, but not the most efficient one.
#   Forming J'J squares the condition number and widens the sparsity pattern.
#   A direct sparse Newton step on the augmented square system (spsolve on [J; C])
#   is included as a baseline, and the timing check compares the two.
#   scipy.optimize.least_squares (trf with tr_solver='lsmr') was also tried on
#   the same system, but took about 370 s for 13 evaluations at N = 150, so it
#   is left out of the timing table.
#
#   Gauss-Newton is the better tool when the problem is overdetermined (fitting
#   measurements, more data than unknowns) or rank-deficient. This script showcases
#   the tooling on a square root-finding problem. It is not a recommendation to use
#   Gauss-Newton instead of Newton for square equilibrium problems.
#
# OUTPUTS
#   A printed summary (power ramp, final solve, energy balance, timing table) and
#   a PNG with four panels: temperature map, convergence history, Jacobian sparsity
#   pattern, and a mid-plate profile comparing nonlinear and constant conductivity.
#

import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as scis
import scipy.sparse.linalg as scisl

import gaussnewton

BETA = 0.5
EPS = 1.0
TSET = 1.3
HOT_SPOTS = [(0.30, 0.40, 8.0, 0.08), (0.70, 0.60, 6.0, 0.10), (0.50, 0.85, 4.0, 0.06)]
RAMP = [0.25, 0.50, 0.75]
FULL_POWER = 1.0
EPSTOP = 1.0e-8
NEWTON_TOL = 1.0e-10

def grid_edges(N):
  idx = np.arange(N * N).reshape((N, N))
  pc = [idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()]
  pn = [idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()]
  return np.concatenate(pc), np.concatenate(pn)

def hot_spot_density(N):
  s = (np.arange(N) + 0.5) / N
  X, Y = np.meshgrid(s, s, indexing = 'ij')
  q = np.zeros((N, N))
  for xc, yc, amp, sig in HOT_SPOTS:
    q += amp * np.exp(-((X - xc) ** 2 + (Y - yc) ** 2) / (2.0 * sig ** 2))
  return q.ravel()

class Plate:

  def __init__(self, N, beta, eps, tset):
    self.N = N
    self.n = N * N
    self.h = 1.0 / N
    self.beta = beta
    self.eps = eps
    self.qdens = hot_spot_density(N)
    self.q = np.zeros(self.n)
    self.pc, self.pn = grid_edges(N)
    mask = np.zeros((N, N), dtype = bool)
    mask[:, 0] = True
    mask[:, -1] = True
    self.bidx = np.flatnonzero(mask.ravel())
    self.C = scis.csr_matrix(np.hstack((np.full((1, self.n), 1.0 / self.n), np.zeros((1, 1)))))
    self.dC = np.array([tset], dtype = float)

  def set_power(self, P):
    self.q = P * self.qdens

  def evaluate(self, x):
    n, h, beta, eps = self.n, self.h, self.beta, self.eps
    T = x[:n]
    Ts = x[n]
    pc, pn, bidx = self.pc, self.pn, self.bidx

    k = 1.0 + beta * (T - 1.0)
    kf = 0.5 * (k[pc] + k[pn])
    d = T[pn] - T[pc]

    r = np.bincount(pc, weights = kf * d, minlength = n) + h * h * self.q
    r[bidx] -= h * eps * (T[bidx] ** 4 - Ts ** 4)

    diag = np.bincount(pc, weights = 0.5 * beta * d - kf, minlength = n)
    diag[bidx] -= 4.0 * h * eps * T[bidx] ** 3

    rows = np.concatenate((pc, np.arange(n), bidx))
    cols = np.concatenate((pn, np.arange(n), np.full(bidx.size, n)))
    vals = np.concatenate((kf + 0.5 * beta * d, diag, np.full(bidx.size, 4.0 * h * eps * Ts ** 3)))
    J = scis.csr_matrix((vals, (rows, cols)), shape = (n, n + 1))
    return r, J

def augmented(plate, x):
  r, J = plate.evaluate(x)
  G = np.hstack((r, plate.C @ x - plate.dC))
  JG = scis.vstack((J, plate.C), format = 'csc')
  return G, JG

def check_jacobian(seed):
  rng = np.random.default_rng(seed)
  p = Plate(8, BETA, EPS, TSET)
  p.set_power(FULL_POWER)
  x = 1.0 + 0.2 * rng.standard_normal(p.n + 1)
  _, J = p.evaluate(x)
  Jd = J.toarray()
  Jfd = np.zeros_like(Jd)
  step = 1.0e-6
  for k in range(x.size):
    e = np.zeros(x.size)
    e[k] = step
    Jfd[:, k] = (p.evaluate(x + e)[0] - p.evaluate(x - e)[0]) / (2.0 * step)
  return np.max(np.abs(Jd - Jfd)) / (1.0 + np.max(np.abs(Jd)))

def make_R(plate, hist):
  def R(x):
    r, J = plate.evaluate(x)
    if hist is not None:
      hist.append(max(np.max(np.abs(r)), np.max(np.abs(plate.C @ x - plate.dC))))
    return r, J
  return R

def newton_direct(plate, x0, kmax = 50):
  x = np.array(x0, dtype = float)
  G, JG = augmented(plate, x)
  hist = [np.max(np.abs(G))]
  for k in range(kmax + 1):
    if hist[-1] <= NEWTON_TOL:
      return x, k, True, hist
    if k == kmax:
      break
    dx = scisl.spsolve(JG, -G)
    f0 = 0.5 * G @ G
    a = 1.0
    while True:
      Gt, JGt = augmented(plate, x + a * dx)
      if 0.5 * Gt @ Gt <= f0 * (1.0 - 2.0e-4 * a) or a < 1.0e-6:
        break
      a *= 0.5
    x = x + a * dx
    G, JG = Gt, JGt
    hist.append(np.max(np.abs(G)))
  return x, kmax, False, hist

def timed(fn, repeats):
  fn()
  times = []
  out = None
  for _ in range(repeats):
    t0 = time.perf_counter()
    out = fn()
    times.append(time.perf_counter() - t0)
  return float(np.median(times)), out

def main():
  parser = argparse.ArgumentParser(description = 'Steady nonlinear plate with thermostat solved by sparse Gauss-Newton.')
  parser.add_argument('--n', type = int, default = 150, help = 'grid cells per side (unknowns = n*n + 1)')
  parser.add_argument('--timing', dest = 'timing', action = 'store_true', help = 'compare solver timings (default)')
  parser.add_argument('--no-timing', dest = 'timing', action = 'store_false', help = 'skip the timing comparison')
  parser.set_defaults(timing = True)
  parser.add_argument('--repeats', type = int, default = 3, help = 'timed repetitions per solver (median reported)')
  parser.add_argument('--outdir', default = '.', help = 'directory for the PNG figure')
  parser.add_argument('--show', action = 'store_true', help = 'show the figure interactively')
  args = parser.parse_args()
  if args.n < 3:
    parser.error('--n must be at least 3')
  if args.repeats < 1:
    parser.error('--repeats must be at least 1')

  import matplotlib
  if not args.show:
    matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  N = args.n
  print('--- Jacobian check (8 x 8 finite differences) ---')
  jerr = check_jacobian(1)
  print('max relative Jacobian error = {:.3e}'.format(jerr))
  if jerr > 1.0e-7:
    print('Jacobian check FAILED')
    sys.exit(1)

  plate = Plate(N, BETA, EPS, TSET)
  n = plate.n
  x = np.hstack((np.ones(n), 1.0))

  print('--- power ramp: N = {} ({} unknowns) ---'.format(N, n + 1))
  for P in RAMP:
    plate.set_power(P)
    res = gaussnewton.solveSparse(make_R(plate, None), x0 = x, constraints = (plate.C, plate.dC), line_search = True, epstop = EPSTOP, kmax = 100)
    if not res['converged']:
      print('ramp P = {} did not converge'.format(P))
      sys.exit(1)
    x = res['x']
    print('P = {:.2f}: iters = {:2d}, Ts = {:.6f}, rnorm = {:.3e}'.format(P, res['iters'], x[n], res['rnorm']))

  x_ramp = x.copy()
  plate.set_power(FULL_POWER)

  print('--- final solve at P = {:.2f} (Gauss-Newton, sparse KKT) ---'.format(FULL_POWER))
  hist_gn = []
  res = gaussnewton.solveSparse(make_R(plate, hist_gn), x0 = x_ramp, constraints = (plate.C, plate.dC), line_search = True, epstop = EPSTOP, kmax = 100)
  if not res['converged']:
    print('final solve did not converge (criterion = {})'.format(res['criterion']))
    sys.exit(1)
  x = res['x']
  print('iters = {}, criterion = {}, residual evaluations = {}'.format(res['iters'], res['criterion'], len(hist_gn)))
  print('max |r| = {:.3e}, thermostat residual = {:.3e}'.format(np.max(np.abs(plate.evaluate(x)[0])), abs(plate.C @ x - plate.dC)[0]))

  print('--- direct sparse Newton baseline on the same system ---')
  x_nt, nt_iters, nt_ok, hist_nt = newton_direct(plate, x_ramp)
  print('iters = {}, converged = {}'.format(nt_iters, nt_ok))

  T = x[:n]
  Ts = x[n]
  print('thermostat: Ts = {:.6f}, mean(T) = {:.6f} (setpoint {}), max(T) = {:.6f}'.format(Ts, np.mean(T), TSET, np.max(T)))

  power_in = plate.h * plate.h * np.sum(plate.q)
  radiated = plate.h * EPS * np.sum(T[plate.bidx] ** 4 - Ts ** 4)
  print('energy balance: input = {:.6e}, radiated = {:.6e}'.format(power_in, radiated))

  print('--- constant-conductivity reference (beta = 0) ---')
  plate_const = Plate(N, 0.0, EPS, TSET)
  plate_const.set_power(FULL_POWER)
  res_const = gaussnewton.solveSparse(make_R(plate_const, None), x0 = x, constraints = (plate_const.C, plate_const.dC), line_search = True, epstop = EPSTOP, kmax = 100)
  print('iters = {}, converged = {}'.format(res_const['iters'], res_const['converged']))
  T_const = res_const['x'][:n]

  if args.timing:
    print('--- timing (median of {} runs, one warm-up, all start from the ramp solution) ---'.format(args.repeats))
    t_gn, res_gn = timed(lambda: gaussnewton.solveSparse(make_R(plate, None), x0 = x_ramp, constraints = (plate.C, plate.dC), line_search = True, epstop = EPSTOP, kmax = 100), args.repeats)
    t_nt, res_nt = timed(lambda: newton_direct(plate, x_ramp), args.repeats)

    rows = [('sparse Gauss-Newton (solveSparse)', t_gn, res_gn['iters'], res_gn['x']),
            ('direct sparse Newton (spsolve on [J; C])', t_nt, res_nt[1], res_nt[0])]
    print('{:<42} {:>10} {:>8} {:>12} {:>14}'.format('method', 'time [s]', 'iters', 'max |G|', 'max |x - x_gn|'))
    for name, t, it, xs in rows:
      G = augmented(plate, xs)[0]
      print('{:<42} {:>10.3f} {:>8d} {:>12.3e} {:>14.3e}'.format(name, t, it, np.max(np.abs(G)), np.max(np.abs(xs - x))))

  print('--- figure ---')
  s = (np.arange(N) + 0.5) / N
  Tgrid = T.reshape((N, N))
  fig, axes = plt.subplots(2, 2, figsize = (12, 10))
  fig.suptitle('Steady plate, N = {}, P = {}, mean(T) = {}, Ts = {:.3f}'.format(N, FULL_POWER, TSET, Ts))

  ax = axes[0, 0]
  im = ax.imshow(Tgrid.T, origin = 'lower', extent = (0, 1, 0, 1), cmap = 'inferno')
  ax.contour(s, s, plate.qdens.reshape((N, N)).T, colors = 'c', linewidths = 0.8, linestyles = 'dashed')
  fig.colorbar(im, ax = ax, label = 'temperature T')
  ax.set_title('temperature (cyan: heat-source contours)')
  ax.set_xlabel('x')
  ax.set_ylabel('y (radiating edges at y = 0 and y = 1)')

  ax = axes[0, 1]
  ax.semilogy(np.arange(1, len(hist_gn) + 1), hist_gn, 'o-', ms = 3, label = 'Gauss-Newton (per residual evaluation)')
  ax.semilogy(np.arange(len(hist_nt)), hist_nt, 's-', ms = 3, label = 'direct Newton (per iteration)')
  ax.set_title('convergence: max |residual|')
  ax.set_xlabel('evaluation (Gauss-Newton) / iteration (Newton)')
  ax.grid(True, which = 'both')
  ax.legend()

  ax = axes[1, 0]
  J = augmented(plate, x)[1]
  ax.spy(J, markersize = 0.05)
  ax.set_title('Jacobian sparsity (augmented, {} x {})'.format(*J.shape))

  ax = axes[1, 1]
  ax.plot(s, Tgrid[:, N // 2], label = 'nonlinear k(T), beta = {}'.format(BETA))
  ax.plot(s, T_const.reshape((N, N))[:, N // 2], '--', label = 'constant k (beta = 0)')
  ax.set_title('mid-plate profile at y = 0.5')
  ax.set_xlabel('x')
  ax.set_ylabel('temperature T')
  ax.grid(True)
  ax.legend()

  fig.tight_layout()
  os.makedirs(args.outdir, exist_ok = True)
  path = os.path.join(args.outdir, 'demo-gaussnewton.png')
  fig.savefig(path, dpi = 120)
  print('saved {}'.format(path))
  if args.show:
    plt.show()
  plt.close(fig)

  print('done.')

if __name__ == '__main__':
  main()
