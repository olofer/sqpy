#
# Tests the LP special case of the IPM solvers (F(x) = c'x, zero Hessian) against scipy linprog (HiGHS) and CVXOPT.
#
#   min c'x, s.t. E * x <= f, and C * x = d
#
# Generated LPs are bounded (box constraints) and strictly feasible at a known interior point x0,
# which is passed to the solvers as the starting point. The optimal x is not unique in general,
# so only the objective value and the constraint violations are compared.
#
# Run like so:
#
#   python3 test-lp-vs-refs.py
#   python3 test-lp-vs-refs.py --seeds 10 --eps 1.0e-9
#

import argparse
import sys

import numpy as np
import scipy.sparse as scis
from scipy.optimize import linprog

import ipmlineq

try:
  import cvxopt
  import cvxopt.solvers
  cvxopt.solvers.options['show_progress'] = False
  cvxopt.solvers.options['reltol'] = 1.0e-8
  cvxopt.solvers.options['abstol'] = 1.0e-9
  HAVE_CVXOPT = True
except ImportError:
  HAVE_CVXOPT = False

# (number of variables, number of extra inequalities besides the box, number of equalities, zero objective)
CASES = [
  (5, 0, 0, False),
  (20, 10, 0, False),
  (50, 40, 0, False),
  (20, 10, 1, False),
  (30, 20, 3, False),
  (20, 10, 0, True),
]

# Hessian variants: dense zeros, sparse matrix with no stored entries, sparse matrix with explicitly stored zeros
HESSIAN_VARIANTS = ['dense', 'sparse-empty', 'sparse-zeros']

def make_lp(rng, nx, nineq, neq, zero_obj):
  x0 = rng.uniform(-0.5, 0.5, nx)
  Ebox = np.vstack((np.eye(nx), -1.0 * np.eye(nx)))
  Eextra = rng.standard_normal((nineq, nx))
  E = np.vstack((Ebox, Eextra))
  f = np.hstack((np.ones(nx), np.ones(nx), Eextra.dot(x0) + rng.uniform(0.1, 1.0, nineq)))
  C = rng.standard_normal((neq, nx))
  d = C.dot(x0)
  c = np.zeros(nx) if zero_obj else rng.standard_normal(nx)
  return c, E, f, C, d, x0

def make_hessian(variant, nx):
  if variant == 'dense':
    return np.zeros((nx, nx))
  if variant == 'sparse-empty':
    return scis.csr_array((nx, nx))
  idx = np.arange(nx)
  return scis.csr_array((np.zeros(nx), (idx, idx)), shape = (nx, nx))

def run_solver(variant, fstype, c, E, f, C, d, x0, eps):
  nx = c.size
  def F(x):
    return float(c.dot(x)), c.copy(), make_hessian(variant, nx)

  if variant == 'dense':
    E_, C_ = E, C
  else:
    E_, C_ = scis.csr_array(E), scis.csr_array(C)

  if C.shape[0] > 0:
    res = ipmlineq.solveDenseOrSparseEq(F, E_, f, C_, d, x0 = x0, epstop = eps)
  elif variant == 'dense':
    res = ipmlineq.solveDense(F, E_, f, x0 = x0, fstype = fstype, epstop = eps)
  else:
    res = ipmlineq.solveSparse(F, E_, f, x0 = x0, fstype = fstype, epstop = eps)
  return res

def ref_linprog(c, E, f, C, d):
  has_eq = C.shape[0] > 0
  res = linprog(c, A_ub = E, b_ub = f, A_eq = C if has_eq else None, b_eq = d if has_eq else None,
                bounds = (None, None), method = 'highs')
  assert res.status == 0, 'linprog failed to solve generated LP (status {})'.format(res.status)
  return res.fun

def ref_cvxopt(c, E, f, C, d):
  has_eq = C.shape[0] > 0
  A = cvxopt.matrix(C) if has_eq else None
  b = cvxopt.matrix(d) if has_eq else None
  sol = cvxopt.solvers.lp(cvxopt.matrix(c), cvxopt.matrix(E), cvxopt.matrix(f), A, b)
  assert sol['status'] == 'optimal', 'CVXOPT status {}'.format(sol['status'])
  return float(sol['primal objective'])

def check_result(res, c, E, f, C, d, refs, tol):
  x = res['x']
  viol_ineq = max(0.0, np.max(E.dot(x) - f))
  viol_eq = np.max(np.abs(C.dot(x) - d)) if C.shape[0] > 0 else 0.0
  viol = max(viol_ineq, viol_eq)
  gap = max(abs(c.dot(x) - ref) / (1.0 + abs(ref)) for ref in refs.values())
  ok = res['converged'] and gap <= tol and viol <= tol * (1.0 + np.max(np.abs(f)))
  return ok, res['iters'], gap, viol

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--seeds', type = int, default = 3, help = 'number of random LPs per case')
  parser.add_argument('--eps', type = float, default = 1.0e-8, help = 'solver stopping tolerance')
  parser.add_argument('--tol', type = float, default = 1.0e-6, help = 'relative tolerance for comparison to references')
  args = parser.parse_args()

  if not HAVE_CVXOPT:
    print('CVXOPT not available: skipping CVXOPT checks')

  nfail = 0
  npass = 0
  nskip = 0

  for (nx, nineq, neq, zero_obj) in CASES:
    print('case: nx = {}, extra ineq = {}, eq = {}, zero objective = {}'.format(nx, nineq, neq, zero_obj))

    for seed in range(args.seeds):
      rng = np.random.default_rng(seed)
      c, E, f, C, d, x0 = make_lp(rng, nx, nineq, neq, zero_obj)
      assert np.all(E.dot(x0) < f)

      refs = {'linprog': ref_linprog(c, E, f, C, d)}
      if HAVE_CVXOPT:
        refs['cvxopt'] = ref_cvxopt(c, E, f, C, d)
        if abs(refs['cvxopt'] - refs['linprog']) > args.tol * (1.0 + abs(refs['linprog'])):
          print('  WARNING: CVXOPT and linprog disagree on seed {}: {} vs {}'.format(seed, refs['cvxopt'], refs['linprog']))

      for variant in HESSIAN_VARIANTS:
        if neq > 0:
          runs = [None]
        else:
          runs = [0, 1, 2]

        for fstype in runs:
          label = 'seed {} hessian {} fstype {}'.format(seed, variant, 'eq' if fstype is None else fstype)
          if fstype == 2 and np.linalg.matrix_rank(E) < nx:
            print('  SKIP {:<40} E is not full column rank (fstype 2 not applicable)'.format(label))
            nskip += 1
            continue

          try:
            res = run_solver(variant, fstype if fstype is not None else 1, c, E, f, C, d, x0, args.eps)
            ok, iters, gap, viol = check_result(res, c, E, f, C, d, refs, args.tol)
            status = 'PASS' if ok else 'FAIL'
            print('  {} {:<40} iters = {:<3} obj gap = {:.2e} max viol = {:.2e}'.format(status, label, iters, gap, viol))
          except Exception as ex:
            ok = False
            print('  ERROR {:<40} {}: {}'.format(label, type(ex).__name__, ex))

          if ok:
            npass += 1
          else:
            nfail += 1

  print('done: {} passed, {} failed, {} skipped'.format(npass, nfail, nskip))
  if nfail > 0:
    sys.exit(1)

if __name__ == '__main__':
  main()
