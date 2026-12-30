#
# Demo: steady viscous Burgers, solved by Newton pseudo-time continuation
# (gaussnewton.solveSparse, method = 'newton', finite tau0).
#
#   python3 demo-newton-ptc.py
#   python3 demo-newton-ptc.py --method burgers --n 40 --nu 0.01
#   python3 demo-newton-ptc.py --method burgers --tau0 0.18 --no-sweep --show
#
# --method selects the equilibrium problem from the PROBLEMS registry. Only
# 'burgers' is registered. A new problem is another builder: a square residual,
# an initial state, a tau0 scaled to that Jacobian, and a plot. A current-driven
# diode stack is the natural next entry (pure Newton diverges there, and a line
# search aborts on the overflow).
#
# PHYSICAL MODEL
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
# WHY PTC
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
# OUTPUTS
#   A printed comparison, a viscosity sweep, a hybr reference check, and a PNG:
#   PTC profile against the linear (no convection) solution, residual histories,
#   face-flux balance, and PTC profiles across the sweep.
#

import argparse
import os
import sys

import numpy as np
import scipy.sparse as scis
import scipy.sparse.linalg as scisl

import gaussnewton

EPSTOP = 1.0e-8
KMAX = 100
SWEEP_FACTORS = (5.0, 2.0, 1.0)
OTHER_ROOT = 1.0e-2

def relerr(x, xref):
  return np.linalg.norm(x - xref) / (1.0 + np.linalg.norm(xref))

def fmt_tau(res):
  tau = res['tau_final']
  if tau is None or not np.isfinite(tau):
    return 'inf'
  return '{:.3e}'.format(tau)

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

def jacobian_error(problem, seed = 1):
  rng = np.random.default_rng(seed)
  u = 0.3 * rng.standard_normal(problem.n)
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
    r, J = problem.evaluate(u)
    if hist is not None:
      hist.append(np.max(np.abs(r)))
    return r, J
  return R

def solve_one(problem, tau0, kmax, epstop, line_search = False, use_ptc = False, hist = None):
  kw = dict(method = 'newton', epstop = epstop, kmax = kmax, line_search = line_search)
  if use_ptc:
    kw['tau0'] = tau0
  cons = problem.constraints()
  if cons is not None:
    kw['constraints'] = cons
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
    print('{:<22} {:>6} {:>6d} {:>12} {:>12.3e} {:>12} {:>14.3e}'.format(
        run['name'], str(res['converged']), res['iters'], crit, res['res1'], fmt_tau(res), np.max(np.abs(res['x'] - xref))))

def stability(problem, u):
  ev = np.linalg.eigvals(problem.evaluate(u)[1].toarray())
  nneg = int(np.sum(ev.real < -1.0e-8))
  return float(np.min(ev.real)), nneg

def make_burgers(args):
  return Burgers(args.n, args.nu)

# --method is the extension point. A new equilibrium problem is a builder
# that returns an object with evaluate, initial, recommended_tau0, constraints,
# probe, and save_figure. Register it here.
PROBLEMS = {
    'burgers' : make_burgers,
}

def parse_args():
  epilog = (
      'Registered problems: {}. '.format(', '.join(sorted(PROBLEMS))) +
      'Add a builder to PROBLEMS: a square residual, an initial state, a tau0 scaled to that Jacobian, and a plot. ' +
      'A current-driven diode stack is the natural next problem.'
  )
  parser = argparse.ArgumentParser(description = 'Steady viscous Burgers equilibrium solved by Newton pseudo-time continuation.', epilog = epilog)
  parser.add_argument('--method', choices = sorted(PROBLEMS), default = 'burgers', help = 'equilibrium problem (registry key in PROBLEMS)')
  parser.add_argument('--n', type = int, default = 40, help = 'interior unknowns (burgers)')
  parser.add_argument('--nu', type = float, default = 0.01, help = 'viscosity (burgers)')
  parser.add_argument('--tau0', type = float, default = None, help = 'pseudo-time step; default h^2/nu for burgers')
  parser.add_argument('--kmax', type = int, default = KMAX, help = 'iteration cap for each solver')
  parser.add_argument('--epstop', type = float, default = EPSTOP, help = 'residual tolerance')
  parser.add_argument('--sweep', dest = 'sweep', action = 'store_true', help = 'viscosity sweep at 5 nu, 2 nu, nu (default)')
  parser.add_argument('--no-sweep', dest = 'sweep', action = 'store_false', help = 'skip the viscosity sweep')
  parser.set_defaults(sweep = True)
  parser.add_argument('--outdir', default = '.', help = 'directory for the PNG figure')
  parser.add_argument('--show', action = 'store_true', help = 'show the figure interactively')
  args = parser.parse_args()
  if args.n < 3:
    parser.error('--n must be at least 3')
  if not np.isfinite(args.nu) or args.nu <= 0.0:
    parser.error('--nu must be positive')
  if args.kmax < 1:
    parser.error('--kmax must be at least 1')
  if not np.isfinite(args.epstop) or args.epstop <= 0.0:
    parser.error('--epstop must be positive')
  if args.tau0 is not None and (not np.isfinite(args.tau0) or args.tau0 <= 0.0):
    parser.error('--tau0 must be positive')
  return args

def run_sweep(n, nu, kmax, epstop):
  print('--- viscosity sweep (tau0 = h^2/nu on each row, independent of --tau0) ---')
  print('{:<10} {:<22} {:>6} {:>6} {:>12} {:>10}'.format('nu', 'method', 'conv', 'iters', 'max |r|', 'max |u|'))
  profiles = []
  for fac in SWEEP_FACTORS:
    problem = Burgers(n, fac * nu)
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

def save_figure(problem, runs, sweep, args):
  import matplotlib
  if not args.show:
    matplotlib.use('Agg')
  import matplotlib.pyplot as plt

  ptc = runs[-1]['res']
  pure = runs[0]['res']
  s, u = problem.with_boundary(ptc['x'])
  _, ulin = problem.with_boundary(problem.linear_solution())
  other = pure['converged'] and relerr(pure['x'], ptc['x']) > OTHER_ROOT

  fig, axes = plt.subplots(2, 2, figsize = (12, 10))
  fig.suptitle('Steady Burgers, n = {}, nu = {}, forcing sin(2 pi x)'.format(problem.n, problem.nu))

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

  ax = axes[0, 1]
  markers = ('o', 's', '^')
  for run, mk in zip(runs, markers):
    hist = run['hist']
    style = mk + '-' if len(hist) <= 60 else '-'
    ax.semilogy(np.arange(1, len(hist) + 1), hist, style, ms = 3, label = run['name'])
  ax.set_title('convergence: max |residual|')
  ax.set_xlabel('residual evaluation')
  ax.grid(True, which = 'both')
  ax.legend()

  ax = axes[1, 0]
  xf, visc, conv = problem.face_flux(ptc['x'])
  total = visc + conv
  predicted = total[0] + np.concatenate((np.zeros(1), np.cumsum(problem.f) * problem.h))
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
      ss, vv = problem.with_boundary(us)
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
    J = problem.evaluate(ptc['x'])[1]
    ax.spy(J, markersize = 4)
    ax.set_title('Jacobian sparsity ({} x {})'.format(*J.shape))
    ax.set_xlabel('column')
    ax.set_ylabel('row')

  fig.tight_layout()
  os.makedirs(args.outdir, exist_ok = True)
  path = os.path.join(args.outdir, 'demo-newton-ptc-{}.png'.format(problem.name))
  fig.savefig(path, dpi = 120)
  print('saved {}'.format(path))
  if args.show:
    plt.show()
  plt.close(fig)
  return path

def main():
  args = parse_args()
  problem = PROBLEMS[args.method](args)
  tau0 = problem.recommended_tau0() if args.tau0 is None else args.tau0

  print('--- Jacobian check (12-unknown grid, finite differences) ---')
  jerr = jacobian_error(problem.probe())
  print('max relative Jacobian error = {:.3e}'.format(jerr))
  if jerr > 1.0e-6:
    print('Jacobian check FAILED')
    sys.exit(1)

  print('--- primary solve: method = {}, n = {}, nu = {}, tau0 = {:.4e} ---'.format(args.method, problem.n, problem.nu, tau0))
  runs = solve_all(problem, tau0, args.kmax, args.epstop)
  print_table(runs)

  ptc = runs[-1]['res']
  if not ptc['converged']:
    print('PTC did not converge (criterion = {})'.format(ptc['criterion']))
    print('tau0 is absolute. For this grid the diffusion scale is nu/h^2 = {:.4e}; try a tau0 near h^2/nu = {:.4e}.'.format(
        problem.nu / problem.h ** 2, problem.recommended_tau0()))
    sys.exit(1)

  ulin = problem.linear_solution()
  print('max |u| = {:.4f} (linear, no convection: {:.4f}), flux-balance error = {:.3e}'.format(
      np.max(np.abs(ptc['x'])), np.max(np.abs(ulin)), problem.flux_balance(ptc['x'])))
  for run in runs:
    res = run['res']
    if not res['converged']:
      continue
    re_min, nneg = stability(problem, res['x'])
    print('{}: min Re(eig J) = {:.3e}, negative eigenvalues = {}'.format(run['name'], re_min, nneg))

  from scipy.optimize import root
  ref = root(lambda u: problem.evaluate(u)[0], problem.initial(), jac = lambda u: problem.evaluate(u)[1].toarray(), method = 'hybr', tol = 1.0e-12)
  print('hybr reference: success = {}, max |r| = {:.3e}, relerr vs PTC = {:.3e}'.format(
      ref.success, np.max(np.abs(ref.fun)), relerr(ref.x, ptc['x'])))

  sweep = run_sweep(problem.n, problem.nu, args.kmax, args.epstop) if args.sweep else None

  print('--- figure ---')
  save_figure(problem, runs, sweep, args)
  print('done.')

if __name__ == '__main__':
  main()
