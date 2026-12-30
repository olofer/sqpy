#
# Demo: square equilibria solved by Newton pseudo-time continuation
# (gaussnewton.solveSparse, method = 'newton', finite tau0).
#
#   python3 demo-newton-ptc.py
#   python3 demo-newton-ptc.py --method burgers --n 40 --nu 0.01
#   python3 demo-newton-ptc.py --method burgers --tau0 0.18 --no-sweep --show
#   python3 demo-newton-ptc.py --method diode
#   python3 demo-newton-ptc.py --method diode --n 8 --current 1e-3 --is 1e-12 --vt 0.026
#   python3 demo-newton-ptc.py --method diode --tau0 208 --no-sweep --show
#
# --method selects the equilibrium problem from the PROBLEMS registry.
# A new problem is another builder: a square residual, an initial state, a
# tau0 scaled to that Jacobian, and a plot.
#
# BURGERS
#   Unit interval, Dirichlet ends u(0) = u(1) = 0, uniform grid h = 1/(n+1).
#   Interior unknowns. Forcing sin(2 pi x). Viscosity nu.
#
#     -nu u_xx + (u^2 / 2)_x = sin(2 pi x)
#
#   The convective term is the centered conservative difference
#   (u_{i+1}^2 - u_{i-1}^2) / (4h). The residual is the left-hand side minus
#   the forcing, so the diffusion block of J is positive definite. The
#   pseudo-time step (J + I/tau) dx = -r is then a descent direction for
#   0.5 |r|^2. tau0 is absolute; the diffusion scale of J is nu/h^2, so the
#   default tau0 is h^2/nu.
#
#   Started from u = 0 at n = 40, nu = 0.01:
#     pure Newton diverges (the residual climbs and oscillates; after 100
#     iterations it is still O(1e3));
#     Newton with a line search stays near the viscous root and does not reach
#     1e-8 within 100 iterations;
#     PTC converges in about 20 iterations to the stable viscous root (no
#     negative Jacobian eigenvalues), and tau grows to about 1e7 so the last
#     steps are pure Newton. The solution matches scipy.optimize.root.
#   At nu >= 0.02 all three solvers find the same root, and pure Newton is
#   faster. tau0 from about 0.3 to 100 times h^2/nu still converges at
#   nu = 0.01; a much smaller tau0 only creeps.
#
# DIODE
#   Series stack of n Shockley diodes to ground, current source I at the top.
#   Unknowns are the node voltages V_1, ..., V_n (V_0 = 0 is ground).
#   Saturation currents decrease geometrically toward the top,
#   Is_k = Is * (1/2)^{k-1}, so the Newton direction from V = 0 is not a
#   scalar multiple of the root.
#
#     I_k = Is_k (exp((V_k - V_{k-1}) / Vt) - 1)
#     r_k = I_k - I_{k+1} - delta_{k n} I     (I_{n+1} = 0)
#
#   Residual = currents leaving the node, so J is the SPD conductance matrix
#   (symmetric tridiagonal). The exact root is V_k = sum_{j=1..k} Vt log(1 + I/Is_j).
#   Default tau0 is 8 Vt/I: at V = 0 the diode conductance is tiny, so
#   (J + I/tau) gives a first step of a few thermal voltages and the stack
#   turns on from the top. tau0 = Vt/I only creeps (the residual migrates
#   down the stack and SER does not grow tau). A much larger tau0 is Newton
#   and overflows. Drops above ~700 Vt are treated as overflow: the residual
#   is inf and J is the identity, so a bad Newton step stops as singular
#   instead of factoring a NaN Jacobian.
#
#   Started from V = 0 at n = 8, I = 1e-3, Is = 1e-12, Vt = 0.026:
#     pure Newton takes a step of order I Vt / Is_min and overflows;
#     Newton with a line search aborts (the undamped trial overflows, and
#     scaling that ray cannot match the unequal drops);
#     PTC converges in about 100 iterations to the analytic stack, tau grows
#     toward Newton, and J at the root has no negative eigenvalues. hybr from
#     zeros also overflows; the analytic voltages are the reference.
#
# OUTPUTS
#   A printed comparison, a parameter sweep, a reference check, and a PNG.
#   Burgers: viscosity sweep; profile vs the linear solution; face-flux
#   balance. Diode: current sweep; profile vs the analytic stack; device
#   currents (all equal to I at the root).
#

import argparse
import os
import sys
import warnings

import numpy as np
import scipy.sparse as scis
import scipy.sparse.linalg as scisl

import gaussnewton

EPSTOP = 1.0e-8
KMAX = 100
SWEEP_FACTORS = (5.0, 2.0, 1.0)
DIODE_SWEEP_FACTORS = (0.2, 0.5, 1.0)
DIODE_IS_RATIO = 0.5
OTHER_ROOT = 1.0e-2
DEFAULT_N = { 'burgers' : 40, 'diode' : 8 }
MIN_N = { 'burgers' : 3, 'diode' : 1 }

def relerr(x, xref):
  return np.linalg.norm(x - xref) / (1.0 + np.linalg.norm(xref))

def fmt_tau(res):
  tau = res['tau_final']
  if tau is None or not np.isfinite(tau):
    return 'inf'
  return '{:.3e}'.format(tau)

def plot_residual_histories(ax, runs):
  # Overflow trials (diode line search) are finite but O(exp(700)). Drop
  # them so the axis follows PTC, not the failed Newton steps. Burgers
  # Newton only climbs to O(1e3), well below the clip.
  markers = ('o', 's', '^')
  parsed = []
  starts = []
  for run, mk in zip(runs, markers):
    hist = np.asarray(run['hist'], dtype = float)
    idx = np.arange(1, hist.size + 1)
    ok = np.isfinite(hist) & (hist > 0.0)
    parsed.append((run, mk, idx, hist, ok))
    if np.any(ok):
      starts.append(hist[ok][0])
  clip = min(1.0e16, 1.0e6 * max(starts)) if starts else 1.0e16
  for run, mk, idx, hist, ok in parsed:
    keep = ok & (hist <= clip)
    if not np.any(keep):
      continue
    style = mk + '-' if np.sum(keep) <= 60 else '-'
    ax.semilogy(idx[keep], hist[keep], style, ms = 3, label = run['name'])
  ax.set_title('convergence: max |residual|')
  ax.set_xlabel('residual evaluation')
  ax.grid(True, which = 'both')
  ax.legend()

def finish_figure(fig, problem, args):
  import matplotlib.pyplot as plt
  fig.tight_layout()
  os.makedirs(args.outdir, exist_ok = True)
  path = os.path.join(args.outdir, 'demo-newton-ptc-{}.png'.format(problem.name))
  fig.savefig(path, dpi = 120)
  print('saved {}'.format(path))
  if args.show:
    plt.show()
  plt.close(fig)
  return path

def hybr_root(problem, x0):
  from scipy.optimize import root
  with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    with np.errstate(over = 'ignore', invalid = 'ignore'):
      try:
        ref = root(lambda u: problem.evaluate(u)[0], x0,
                   jac = lambda u: problem.evaluate(u)[1].toarray(),
                   method = 'hybr', tol = 1.0e-12)
      except Exception as exc:
        return None, str(exc)
  return ref, None

def print_hybr(tag, ref, err, ptc_x):
  if ref is None:
    print('{}: failed ({})'.format(tag, err))
    return
  fun = ref.fun if np.all(np.isfinite(ref.fun)) else np.array([np.nan])
  dx = relerr(ref.x, ptc_x) if np.all(np.isfinite(ref.x)) else np.nan
  print('{}: success = {}, max |r| = {:.3e}, relerr vs PTC = {:.3e}'.format(
      tag, ref.success, np.max(np.abs(fun)), dx))

class Burgers:

  name = 'burgers'

  def __init__(self, n, nu, famp = 1.0):
    self.n = n
    self.nu = nu
    self.famp = famp
    self.h = 1.0 / (n + 1)
    self.x = (np.arange(n) + 1) * self.h
    self.f = famp * np.sin(2.0 * np.pi * self.x)

  def probe(self):
    return Burgers(12, self.nu, self.famp)

  def sample_state(self, rng):
    return 0.3 * rng.standard_normal(self.n)

  def recommended_tau0(self):
    return self.h ** 2 / self.nu

  def constraints(self):
    return None

  def initial(self):
    return np.zeros(self.n)

  def evaluate(self, u):
    # Centered conservative convection (u_{i+1}^2 - u_{i-1}^2) / (4h).
    # d/d u_{i+1} = u_{i+1} / (2h), d/d u_{i-1} = -u_{i-1} / (2h).
    # Ghosts are zero and are not unknowns, so they do not enter J.
    n, h, nu = self.n, self.h, self.nu
    up = np.zeros(n + 2)
    up[1:-1] = u
    left = up[:-2]
    right = up[2:]
    r = -nu * (left - 2.0 * u + right) / h ** 2 + (right ** 2 - left ** 2) / (4.0 * h) - self.f
    diag = np.full(n, 2.0 * nu / h ** 2)
    lower = -u[:-1] / (2.0 * h) - nu / h ** 2
    upper = u[1:] / (2.0 * h) - nu / h ** 2
    J = scis.diags([lower, diag, upper], [-1, 0, 1], shape = (n, n), format = 'csr')
    return r, J

  def linear_solution(self):
    n, h, nu = self.n, self.h, self.nu
    diag = np.full(n, 2.0 * nu / h ** 2)
    off = np.full(n - 1, -nu / h ** 2)
    A = scis.diags([off, diag, off], [-1, 0, 1], format = 'csc')
    return scisl.spsolve(A, self.f)

  def with_boundary(self, u):
    s = np.linspace(0.0, 1.0, self.n + 2)
    v = np.zeros(self.n + 2)
    v[1:-1] = u
    return s, v

  # Face flux between consecutive nodes, including the Dirichlet ghosts.
  # F = -nu (u_R - u_L) / h + (u_L^2 + u_R^2) / 4, so (F_right - F_left) / h
  # is exactly the discrete residual plus the forcing.
  def face_flux(self, u):
    up = np.zeros(self.n + 2)
    up[1:-1] = u
    h = self.h
    visc = -self.nu * np.diff(up) / h
    conv = 0.25 * (up[:-1] ** 2 + up[1:] ** 2)
    xf = h * (np.arange(self.n + 1) + 0.5)
    return xf, visc, conv

  def flux_balance(self, u):
    _, visc, conv = self.face_flux(u)
    total = visc + conv
    div = np.diff(total) / self.h
    return np.max(np.abs(div - self.f))

  def banner(self, tau0):
    return '--- primary solve: method = {}, n = {}, nu = {}, tau0 = {:.4e} ---'.format(
        self.name, self.n, self.nu, tau0)

  def fail_hint(self, tau0):
    print('tau0 is absolute. For this grid the diffusion scale is nu/h^2 = {:.4e}; try a tau0 near h^2/nu = {:.4e}.'.format(
        self.nu / self.h ** 2, self.recommended_tau0()))

  def report(self, runs):
    ptc = runs[-1]['res']
    ulin = self.linear_solution()
    print('max |u| = {:.4f} (linear, no convection: {:.4f}), flux-balance error = {:.3e}'.format(
        np.max(np.abs(ptc['x'])), np.max(np.abs(ulin)), self.flux_balance(ptc['x'])))
    for run in runs:
      res = run['res']
      if not res['converged']:
        continue
      re_min, nneg = stability(self, res['x'])
      print('{}: min Re(eig J) = {:.3e}, negative eigenvalues = {}'.format(run['name'], re_min, nneg))

  def check_reference(self, ptc_x):
    ref, err = hybr_root(self, self.initial())
    print_hybr('hybr reference', ref, err, ptc_x)

  def run_sweep(self, kmax, epstop):
    print('--- viscosity sweep (tau0 = h^2/nu on each row, independent of --tau0) ---')
    print('{:<10} {:<22} {:>6} {:>6} {:>12} {:>10}'.format('nu', 'method', 'conv', 'iters', 'max |r|', 'max |u|'))
    profiles = []
    for fac in SWEEP_FACTORS:
      problem = Burgers(self.n, fac * self.nu, self.famp)
      tau0 = problem.recommended_tau0()
      runs = solve_all(problem, tau0, kmax, epstop)
      ptc = runs[-1]['res']
      for run in runs:
        res = run['res']
        print('{:<10.4g} {:<22} {:>6} {:>6d} {:>12.3e} {:>10.3f}'.format(
            problem.nu, run['name'], str(res['converged']), res['iters'], res['res1'], np.max(np.abs(res['x']))))
      if ptc['converged']:
        other = runs[0]['res']['converged'] and relerr(runs[0]['res']['x'], ptc['x']) > OTHER_ROOT
        profiles.append((problem.nu, ptc['x'], other))
      else:
        print('  PTC did not converge at nu = {:.4g} (criterion = {})'.format(problem.nu, ptc['criterion']))
    return profiles

  def save_figure(self, runs, sweep, args):
    import matplotlib
    if not args.show:
      matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ptc = runs[-1]['res']
    pure = runs[0]['res']
    s, u = self.with_boundary(ptc['x'])
    _, ulin = self.with_boundary(self.linear_solution())
    other = pure['converged'] and relerr(pure['x'], ptc['x']) > OTHER_ROOT

    fig, axes = plt.subplots(2, 2, figsize = (12, 10))
    fig.suptitle('Steady Burgers, n = {}, nu = {}, forcing sin(2 pi x)'.format(self.n, self.nu))

    ax = axes[0, 0]
    ax.plot(s, ulin, '--', color = '0.5', label = 'linear (no convection)')
    ax.plot(s, u, label = 'Newton-PTC')
    ax.set_title('velocity')
    ax.set_xlabel('x')
    ax.set_ylabel('u')
    ax.grid(True)
    ax.legend()
    if other:
      ax.text(0.02, 0.02, 'pure Newton found another root, max |u| = {:.2f}'.format(np.max(np.abs(pure['x']))),
              transform = ax.transAxes, fontsize = 8, va = 'bottom')

    plot_residual_histories(axes[0, 1], runs)

    ax = axes[1, 0]
    xf, visc, conv = self.face_flux(ptc['x'])
    total = visc + conv
    predicted = total[0] + np.concatenate((np.zeros(1), np.cumsum(self.f) * self.h))
    ax.plot(xf, visc, label = 'viscous, -nu u_x')
    ax.plot(xf, conv, label = 'convective, avg(u^2/2)')
    ax.plot(xf, total, label = 'total face flux')
    ax.plot(xf, predicted, 'k--', lw = 1.0, label = 'left flux + integrated forcing')
    ax.set_title('face-flux balance')
    ax.set_xlabel('x')
    ax.set_ylabel('flux')
    ax.grid(True)
    ax.legend(fontsize = 8, loc = 'upper left')

    ax = axes[1, 1]
    if sweep:
      for nu, us, took_other in sweep:
        ss, vv = self.with_boundary(us)
        label = 'nu = {:.3g}'.format(nu)
        if took_other:
          label += ' (Newton took another root)'
        ax.plot(ss, vv, label = label)
      ax.set_title('PTC profiles across the viscosity sweep')
      ax.set_xlabel('x')
      ax.set_ylabel('u')
      ax.grid(True)
      ax.legend(fontsize = 8)
    else:
      J = self.evaluate(ptc['x'])[1]
      ax.spy(J, markersize = 4)
      ax.set_title('Jacobian sparsity ({} x {})'.format(*J.shape))
      ax.set_xlabel('column')
      ax.set_ylabel('row')

    return finish_figure(fig, self, args)

class DiodeStack:

  name = 'diode'

  def __init__(self, n, Is, Vt, current):
    self.n = n
    self.Is = Is
    self.Vt = Vt
    self.current = current
    self.Is_dev = Is * (DIODE_IS_RATIO ** np.arange(n))

  def probe(self):
    return DiodeStack(8, self.Is, self.Vt, self.current)

  def sample_state(self, rng):
    return 0.2 * self.Vt * rng.standard_normal(self.n)

  def recommended_tau0(self):
    return 8.0 * self.Vt / self.current

  def constraints(self):
    return None

  def initial(self):
    return np.zeros(self.n)

  def _drops(self, v):
    vprev = np.empty(self.n)
    vprev[0] = 0.0
    if self.n > 1:
      vprev[1:] = v[:-1]
    return v - vprev

  def evaluate(self, v):
    # KCL at each node: current down the diode below minus current down the
    # diode above, minus the injected current at the top. J is the nodal
    # conductance matrix (SPD, symmetric tridiagonal). Drops that overflow
    # exp are reported as inf residual with J = I so Newton stops cleanly.
    n, Is, Vt = self.n, self.Is_dev, self.Vt
    v = np.asarray(v, dtype = float).ravel()
    if v.size != n or not np.all(np.isfinite(v)):
      return np.full(n, np.inf), scis.identity(n, format = 'csr')
    dv = self._drops(v)
    if np.any(dv > 700.0 * Vt):
      return np.full(n, np.inf), scis.identity(n, format = 'csr')
    Id = Is * np.expm1(dv / Vt)
    Iup = np.zeros(n)
    if n > 1:
      Iup[:-1] = Id[1:]
    r = Id - Iup
    r[-1] -= self.current
    g = (Is / Vt) * np.exp(dv / Vt)
    diag = np.array(g, copy = True)
    if n > 1:
      diag[:-1] += g[1:]
      lower = -g[1:]
      upper = -g[1:]
      J = scis.diags([lower, diag, upper], [-1, 0, 1], shape = (n, n), format = 'csr')
    else:
      J = scis.diags([diag], [0], shape = (n, n), format = 'csr')
    return r, J

  def analytic_solution(self):
    return np.cumsum(self.Vt * np.log(1.0 + self.current / self.Is_dev))

  def diode_currents(self, v):
    return self.Is_dev * np.expm1(self._drops(v) / self.Vt)

  def kcl_error(self, v):
    return np.max(np.abs(self.evaluate(v)[0]))

  def with_ground(self, v):
    s = np.arange(self.n + 1, dtype = float)
    w = np.zeros(self.n + 1)
    w[1:] = v
    return s, w

  def banner(self, tau0):
    return '--- primary solve: method = {}, n = {}, I = {:.3e}, Is = {:.3e}, Vt = {:.4g}, tau0 = {:.4e} ---'.format(
        self.name, self.n, self.current, self.Is, self.Vt, tau0)

  def fail_hint(self, tau0):
    print('tau0 is absolute. At the root the conductance scale is I/Vt = {:.4e}; try a tau0 near 8 Vt/I = {:.4e}.'.format(
        self.current / self.Vt, self.recommended_tau0()))

  def report(self, runs):
    ptc = runs[-1]['res']
    vex = self.analytic_solution()
    print('V_top = {:.6f} (analytic {:.6f}), max |V - V_exact| = {:.3e}, KCL error = {:.3e}'.format(
        ptc['x'][-1], vex[-1], np.max(np.abs(ptc['x'] - vex)), self.kcl_error(ptc['x'])))
    Idev = self.diode_currents(ptc['x'])
    print('device currents: min = {:.6e}, max = {:.6e}, I = {:.6e}'.format(
        np.min(Idev), np.max(Idev), self.current))
    for run in runs:
      res = run['res']
      if not res['converged'] or not np.all(np.isfinite(res['x'])):
        continue
      re_min, nneg = stability(self, res['x'])
      print('{}: min Re(eig J) = {:.3e}, negative eigenvalues = {}'.format(run['name'], re_min, nneg))

  def check_reference(self, ptc_x):
    vex = self.analytic_solution()
    print('analytic reference: max |V - V_exact| vs PTC = {:.3e}'.format(np.max(np.abs(ptc_x - vex))))
    ref0, err0 = hybr_root(self, self.initial())
    print_hybr('hybr from zeros', ref0, err0, ptc_x)
    refa, erra = hybr_root(self, vex)
    print_hybr('hybr from analytic', refa, erra, ptc_x)

  def run_sweep(self, kmax, epstop):
    print('--- current sweep (tau0 = 8 Vt/I on each row, independent of --tau0) ---')
    print('{:<10} {:<22} {:>6} {:>6} {:>12} {:>10}'.format('I', 'method', 'conv', 'iters', 'max |r|', 'V_top'))
    profiles = []
    for fac in DIODE_SWEEP_FACTORS:
      problem = DiodeStack(self.n, self.Is, self.Vt, fac * self.current)
      tau0 = problem.recommended_tau0()
      runs = solve_all(problem, tau0, kmax, epstop)
      ptc = runs[-1]['res']
      for run in runs:
        res = run['res']
        vmax = res['x'][-1] if res['converged'] and np.all(np.isfinite(res['x'])) else np.nan
        print('{:<10.4g} {:<22} {:>6} {:>6d} {:>12.3e} {:>10.3f}'.format(
            problem.current, run['name'], str(res['converged']), res['iters'], res['res1'], vmax))
      if ptc['converged']:
        other = runs[0]['res']['converged'] and relerr(runs[0]['res']['x'], ptc['x']) > OTHER_ROOT
        profiles.append((problem.current, ptc['x'], other))
      else:
        print('  PTC did not converge at I = {:.4g} (criterion = {})'.format(problem.current, ptc['criterion']))
    return profiles

  def save_figure(self, runs, sweep, args):
    import matplotlib
    if not args.show:
      matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ptc = runs[-1]['res']
    s, v = self.with_ground(ptc['x'])
    _, vex = self.with_ground(self.analytic_solution())

    fig, axes = plt.subplots(2, 2, figsize = (12, 10))
    fig.suptitle('Diode stack, n = {}, I = {:.3g}, Is = {:.3g}, Vt = {:.4g}'.format(
        self.n, self.current, self.Is, self.Vt))

    ax = axes[0, 0]
    ax.plot(s, vex, '--', color = '0.5', label = 'analytic stack')
    ax.plot(s, v, label = 'Newton-PTC')
    ax.set_title('node voltage')
    ax.set_xlabel('node')
    ax.set_ylabel('V')
    ax.grid(True)
    ax.legend()

    plot_residual_histories(axes[0, 1], runs)

    ax = axes[1, 0]
    idx = np.arange(1, self.n + 1)
    Idev = self.diode_currents(ptc['x'])
    ax.plot(idx, Idev, 'o-', label = 'device current')
    ax.axhline(self.current, color = 'k', ls = '--', lw = 1.0, label = 'I')
    ax.set_title('diode currents')
    ax.set_xlabel('diode')
    ax.set_ylabel('I')
    ax.grid(True)
    ax.legend(fontsize = 8)

    ax = axes[1, 1]
    if sweep:
      for current, vs, took_other in sweep:
        ss, vv = self.with_ground(vs)
        label = 'I = {:.3g}'.format(current)
        if took_other:
          label += ' (Newton took another root)'
        ax.plot(ss, vv, label = label)
      ax.set_title('PTC profiles across the current sweep')
      ax.set_xlabel('node')
      ax.set_ylabel('V')
      ax.grid(True)
      ax.legend(fontsize = 8)
    else:
      J = self.evaluate(ptc['x'])[1]
      ax.spy(J, markersize = 4)
      ax.set_title('Jacobian sparsity ({} x {})'.format(*J.shape))
      ax.set_xlabel('column')
      ax.set_ylabel('row')

    return finish_figure(fig, self, args)

def jacobian_error(problem, seed = 1):
  rng = np.random.default_rng(seed)
  u = problem.sample_state(rng)
  Jd = problem.evaluate(u)[1].toarray()
  step = 1.0e-6
  err = 0.0
  scale = 1.0
  for k in range(u.size):
    e = np.zeros(u.size)
    e[k] = step
    fd = (problem.evaluate(u + e)[0] - problem.evaluate(u - e)[0]) / (2.0 * step)
    scale = max(scale, np.max(np.abs(Jd[:, k])))
    err = max(err, np.max(np.abs(fd - Jd[:, k])))
  return err / scale

def wrap(problem, hist):
  def R(u):
    with np.errstate(over = 'ignore', invalid = 'ignore'):
      r, J = problem.evaluate(u)
    if hist is not None:
      hist.append(np.max(np.abs(r)) if np.all(np.isfinite(r)) else np.inf)
    return r, J
  return R

def solve_one(problem, tau0, kmax, epstop, line_search = False, use_ptc = False, hist = None):
  kw = dict(method = 'newton', epstop = epstop, kmax = kmax, line_search = line_search)
  if use_ptc:
    kw['tau0'] = tau0
  cons = problem.constraints()
  if cons is not None:
    kw['constraints'] = cons
  with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    return gaussnewton.solveSparse(wrap(problem, hist), x0 = problem.initial(), **kw)

def solve_all(problem, tau0, kmax, epstop):
  specs = [('pure Newton', dict()),
           ('Newton line search', dict(line_search = True)),
           ('Newton-PTC', dict(use_ptc = True))]
  runs = []
  for name, kw in specs:
    hist = []
    res = solve_one(problem, tau0, kmax, epstop, hist = hist, **kw)
    runs.append({ 'name' : name, 'res' : res, 'hist' : hist })
  return runs

def print_table(runs):
  xref = runs[-1]['res']['x']
  print('{:<22} {:>6} {:>6} {:>12} {:>12} {:>12} {:>14}'.format(
      'method', 'conv', 'iters', 'criterion', 'max |r|', 'tau_final', 'max |x-x_ptc|'))
  for run in runs:
    res = run['res']
    crit = res['criterion'] if res['criterion'] is not None else '-'
    dx = np.max(np.abs(res['x'] - xref)) if np.all(np.isfinite(res['x'])) else np.nan
    r1 = res['res1'] if np.isfinite(res['res1']) else np.inf
    print('{:<22} {:>6} {:>6d} {:>12} {:>12.3e} {:>12} {:>14.3e}'.format(
        run['name'], str(res['converged']), res['iters'], crit, r1, fmt_tau(res), dx))

def stability(problem, u):
  ev = np.linalg.eigvals(problem.evaluate(u)[1].toarray())
  nneg = int(np.sum(ev.real < -1.0e-8))
  return float(np.min(ev.real)), nneg

def make_burgers(args):
  return Burgers(args.n, args.nu)

def make_diode(args):
  return DiodeStack(args.n, args.isat, args.vt, args.current)

# --method is the extension point. A new equilibrium problem is a builder
# that returns an object with evaluate, initial, recommended_tau0, constraints,
# probe, sample_state, banner, report, fail_hint, check_reference, run_sweep,
# and save_figure. Register it here.
PROBLEMS = {
    'burgers' : make_burgers,
    'diode' : make_diode,
}

def parse_args():
  epilog = (
      'Registered problems: {}. '.format(', '.join(sorted(PROBLEMS))) +
      'Add a builder to PROBLEMS: a square residual, an initial state, a tau0 scaled to that Jacobian, and a plot.'
  )
  parser = argparse.ArgumentParser(description = 'Square equilibrium problems solved by Newton pseudo-time continuation.', epilog = epilog)
  parser.add_argument('--method', choices = sorted(PROBLEMS), default = 'burgers', help = 'equilibrium problem (registry key in PROBLEMS)')
  parser.add_argument('--n', type = int, default = None, help = 'unknowns (default 40 for burgers, 8 for diode)')
  parser.add_argument('--nu', type = float, default = 0.01, help = 'viscosity (burgers)')
  parser.add_argument('--current', type = float, default = 1.0e-3, help = 'source current (diode)')
  parser.add_argument('--is', dest = 'isat', type = float, default = 1.0e-12, help = 'saturation current (diode)')
  parser.add_argument('--vt', type = float, default = 0.026, help = 'thermal voltage (diode)')
  parser.add_argument('--tau0', type = float, default = None, help = 'pseudo-time step; default h^2/nu for burgers, 8 Vt/I for diode')
  parser.add_argument('--kmax', type = int, default = KMAX, help = 'iteration cap for each solver')
  parser.add_argument('--epstop', type = float, default = EPSTOP, help = 'residual tolerance')
  parser.add_argument('--sweep', dest = 'sweep', action = 'store_true', help = 'parameter sweep (viscosity for burgers, current for diode; default on)')
  parser.add_argument('--no-sweep', dest = 'sweep', action = 'store_false', help = 'skip the parameter sweep')
  parser.set_defaults(sweep = True)
  parser.add_argument('--outdir', default = '.', help = 'directory for the PNG figure')
  parser.add_argument('--show', action = 'store_true', help = 'show the figure interactively')
  args = parser.parse_args()
  if args.n is None:
    args.n = DEFAULT_N[args.method]
  if args.n < MIN_N[args.method]:
    parser.error('--n must be at least {} for method {}'.format(MIN_N[args.method], args.method))
  if args.method == 'burgers' and (not np.isfinite(args.nu) or args.nu <= 0.0):
    parser.error('--nu must be positive')
  if args.method == 'diode':
    if not np.isfinite(args.current) or args.current <= 0.0:
      parser.error('--current must be positive')
    if not np.isfinite(args.isat) or args.isat <= 0.0:
      parser.error('--is must be positive')
    if not np.isfinite(args.vt) or args.vt <= 0.0:
      parser.error('--vt must be positive')
  if args.kmax < 1:
    parser.error('--kmax must be at least 1')
  if not np.isfinite(args.epstop) or args.epstop <= 0.0:
    parser.error('--epstop must be positive')
  if args.tau0 is not None and (not np.isfinite(args.tau0) or args.tau0 <= 0.0):
    parser.error('--tau0 must be positive')
  return args

def main():
  args = parse_args()
  problem = PROBLEMS[args.method](args)
  tau0 = problem.recommended_tau0() if args.tau0 is None else args.tau0

  probe = problem.probe()
  print('--- Jacobian check ({} unknowns, finite differences) ---'.format(probe.n))
  jerr = jacobian_error(probe)
  print('max relative Jacobian error = {:.3e}'.format(jerr))
  if jerr > 1.0e-6:
    print('Jacobian check FAILED')
    sys.exit(1)

  print(problem.banner(tau0))
  runs = solve_all(problem, tau0, args.kmax, args.epstop)
  print_table(runs)

  ptc = runs[-1]['res']
  if not ptc['converged']:
    print('PTC did not converge (criterion = {})'.format(ptc['criterion']))
    problem.fail_hint(tau0)
    sys.exit(1)

  problem.report(runs)
  problem.check_reference(ptc['x'])

  sweep = problem.run_sweep(args.kmax, args.epstop) if args.sweep else None

  print('--- figure ---')
  problem.save_figure(runs, sweep, args)
  print('done.')

if __name__ == '__main__':
  main()
