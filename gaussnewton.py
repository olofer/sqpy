#
# Basic standalone Gauss-Newton methods for nonlinear least squares.
# Requires NUMPY and SCIPY. Dense and sparse Jacobian versions.
#
#   min 0.5 * r(x)' W r(x)
#   min 0.5 * r(x)' W r(x), s.t. C * x = d
#   min 0.5 * r(x)' W r(x), s.t. lb <= x <= ub
#   min 0.5 * r(x)' W r(x), s.t. C * x = d, and lb <= x <= ub
#
# R(x) must return the pair: {residual, Jacobian}, where the residual r is a
# 1D array and the Jacobian is a dense ndarray or a scipy sparse matrix.
# W is a diagonal weight matrix given as a vector (default: all ones).
#
# Equality constraints are handled by solving the KKT system on the free
# variables. Box constraints are handled by a primal active-set strategy.
# The Levenberg-Marquardt damping lam is relative to mean(diag(J' W J)) by
# default, or absolute with lam_mode = 'absolute'.
#
# Run basic tests like so:
#
#   python3 gaussnewton.py --check
#   python3 gaussnewton.py --check --eps 1.0e-8 --dim 50
#   python3 gaussnewton.py --check --eps 1.0e-8 --sparse
#
# https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html
#

import numpy as np
import scipy.sparse as scis
import scipy.sparse.linalg as scisl

# BEGIN CORE CODE

def _objective(r, w):
  return 0.5 * np.sum(w * r * r)

def _normal_eqs(J, r, w):
  g = np.asarray(J.T @ (w * r)).ravel()
  if scis.issparse(J):
    H = (J.T @ scis.diags(w) @ J).tocsc()
  else:
    H = (J.T * w) @ J
  return g, H

def _effective_lam(H, lam, lam_mode):
  if lam_mode == 'absolute':
    return lam
  diagH = H.diagonal() if scis.issparse(H) else np.diag(H)
  scale = np.mean(diagH)
  if not np.isfinite(scale) or scale <= 0.0:
    return lam
  return lam * scale

def _lagrangian_grad(g, C, y):
  if C is None:
    return g
  return g + C.T @ y

def _wrong_sign(x, lb, ub, lg):
  return ((x <= lb) & (lg < 0.0)) | ((x >= ub) & (lg > 0.0))

def _at_bound_outward(x, dx, lb, ub):
  return ((x <= lb) & (dx < 0.0)) | ((x >= ub) & (dx > 0.0))

def _trial_point(x, dx, a, lb, ub, lo, hi):
  xt = x + a * dx
  xt[lo] = lb[lo]
  xt[hi] = ub[hi]
  return np.clip(xt, lb, ub)

def _kkt_step(H, g, lam_eff, C, cres, free, sparse):
  n = g.size
  idx = np.flatnonzero(free)
  nf = idx.size
  dx = np.zeros(n)

  if nf == 0:
    y = None
    if C is not None:
      Cd = C.toarray() if scis.issparse(C) else C
      y = np.linalg.lstsq(Cd.T, -g, rcond = None)[0]
    return dx, y

  gf = g[idx]
  if sparse:
    Hf = H[idx, :][:, idx] + lam_eff * scis.identity(nf, format = 'csc')
  else:
    Hf = H[np.ix_(idx, idx)] + lam_eff * np.eye(nf)

  if C is None:
    if sparse:
      dx[idx] = scisl.spsolve(Hf, -gf)
    else:
      dx[idx] = np.linalg.solve(Hf, -gf)
    return dx, None

  m = C.shape[0]
  Cf = C[:, idx]
  rhs = np.hstack((-gf, cres))
  if sparse:
    K = scis.bmat([[Hf, Cf.T], [Cf, None]], format = 'csc')
    sol = scisl.spsolve(K, rhs)
  else:
    K = np.block([[Hf, Cf.T], [Cf, np.zeros((m, m))]])
    sol = np.linalg.solve(K, rhs)

  dx[idx] = sol[:nf]
  return dx, sol[nf:]

def _make_bounds(bounds, nx):
  lb = np.full(nx, -np.inf)
  ub = np.full(nx, np.inf)
  if bounds is not None:
    lo, up = bounds
    if lo is not None:
      lb = np.array(np.broadcast_to(np.asarray(lo, dtype = float), (nx, )))
    if up is not None:
      ub = np.array(np.broadcast_to(np.asarray(up, dtype = float), (nx, )))
  assert not np.any(np.isnan(lb)) and not np.any(np.isnan(ub))
  assert np.all(lb <= ub)
  return lb, ub

def _make_constraints(constraints, nx, sparse):
  if constraints is None:
    return None, None
  C, d = constraints
  d = np.array(d, dtype = float).ravel()
  if sparse:
    C = scis.csc_matrix(C)
  else:
    C = C.toarray() if scis.issparse(C) else np.array(C, dtype = float)
  assert C.ndim == 2 and C.shape[1] == nx
  assert C.shape[0] == d.size and d.size > 0
  return C, d

def _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, sparse):
  assert callable(R)
  assert x0 is not None
  assert lam_mode in ('relative', 'absolute')
  assert lam >= 0.0
  assert 0.0 < eta <= 1.0

  x = np.array(x0, dtype = float).ravel()
  assert np.all(np.isfinite(x))
  nx = x.size

  lb, ub = _make_bounds(bounds, nx)
  x = np.clip(x, lb, ub)
  fixedVars = lb == ub

  r, J = R(x)
  assert isinstance(r, np.ndarray) and r.ndim == 1
  assert np.all(np.isfinite(r))
  nr = r.size

  useSparse = scis.issparse(J)
  if sparse is not None:
    assert useSparse == sparse, 'Jacobian sparsity does not match the requested solver'
  assert J.shape == (nr, nx)

  w = np.ones(nr) if weights is None else np.array(weights, dtype = float).ravel()
  assert w.shape == (nr, ) and np.all(np.isfinite(w)) and np.all(w >= 0.0)

  C, d = _make_constraints(constraints, nx, useSparse)

  W = fixedVars.copy()
  k = 0
  isConverged = False
  criterion = None
  while True:
    f = _objective(r, w)
    g, H = _normal_eqs(J, r, w)
    lam_eff = _effective_lam(H, lam, lam_mode)
    cres = None if C is None else d - C @ x

    released = False
    while True:
      dx, y = _kkt_step(H, g, lam_eff, C, cres, ~W, useSparse)
      blocked = _at_bound_outward(x, dx, lb, ub) & ~W
      if np.any(blocked):
        W = W | blocked
        continue
      if not released:
        lg = _lagrangian_grad(g, C, y)
        leaving = W & ~fixedVars & _wrong_sign(x, lb, ub, lg)
        if np.any(leaving):
          W = W & ~leaving
          released = True
          continue
      break

    lg = _lagrangian_grad(g, C, y)
    free = ~W
    res1 = np.max(np.abs(lg[free])) if np.any(free) else 0.0
    resC = 0.0 if C is None else np.max(np.abs(cres))
    thrL = (1.0 + np.max(np.abs(g))) * epstop
    thrC = epstop * (1.0 + (0.0 if C is None else np.max(np.abs(d))))
    feasible = resC <= thrC and not np.any(W & ~fixedVars & _wrong_sign(x, lb, ub, lg))

    if verbose:
      print('k={} : fx = {:.6e}, res1 = {:.3e}, resC = {:.3e}, nfixed = {}'.format(k, f, res1, resC, np.sum(W)))

    if feasible and res1 <= thrL:
      isConverged = True
      criterion = 'gradient'
      break

    if feasible and np.max(np.abs(dx)) <= epstop * (1.0 + np.max(np.abs(x))):
      isConverged = True
      criterion = 'step'
      break

    if k == kmax:
      break

    neg = (dx < 0.0) & ~W
    pos = (dx > 0.0) & ~W
    tmax = np.full(nx, np.inf)
    tmax[neg] = (lb[neg] - x[neg]) / dx[neg]
    tmax[pos] = (ub[pos] - x[pos]) / dx[pos]
    tmax = np.maximum(tmax, 0.0)
    amax = np.min(tmax)

    capped = amax < eta
    alpha = amax if capped else eta
    hit = capped & (tmax <= amax)
    slope = g @ dx

    noHit = np.zeros(nx, dtype = bool)
    xt = _trial_point(x, dx, alpha, lb, ub, hit & neg, hit & pos)
    rt, Jt = R(xt)

    if line_search and slope < 0.0:
      ft = _objective(rt, w)
      nback = 0
      while ft > f + 1.0e-4 * alpha * slope and nback < 30:
        alpha *= 0.5
        nback += 1
        xt = _trial_point(x, dx, alpha, lb, ub, noHit, noHit)
        rt, Jt = R(xt)
        ft = _objective(rt, w)
      if ft > f + 1.0e-4 * alpha * slope:
        criterion = 'linesearch'
        break
      if nback > 0:
        hit = noHit

    x = xt
    r = rt
    J = Jt
    W = W | hit
    k += 1

  return { 'iters' : k,
           'converged' : isConverged,
           'criterion' : criterion,
           'sparse' : useSparse,
           'x' : x,
           'fx' : f,
           'res1' : res1,
           'rnorm' : np.sqrt(np.sum(w * r * r)),
           'lam_final' : lam_eff,
           'y' : y,
           'resC' : resC,
           'active' : W.copy() }

#
# Automatic simple common interface
#
def solve(R, x0 = None, weights = None, constraints = None, bounds = None, lam = 1.0e-10, lam_mode = 'relative', line_search = False, kmax = 50, epstop = 1.0e-6, eta = 0.95, verbose = False):
  return _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, sparse = None)

def solveDense(R, x0 = None, weights = None, constraints = None, bounds = None, lam = 1.0e-10, lam_mode = 'relative', line_search = False, kmax = 50, epstop = 1.0e-6, eta = 0.95, verbose = False):
  return _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, sparse = False)

def solveSparse(R, x0 = None, weights = None, constraints = None, bounds = None, lam = 1.0e-10, lam_mode = 'relative', line_search = False, kmax = 50, epstop = 1.0e-6, eta = 0.95, verbose = False):
  return _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, sparse = True)

# BEGIN TEST/MAIN CODE

if __name__ == '__main__':

  import argparse
  import sys
  from scipy.optimize import least_squares, lsq_linear, minimize

  parser = argparse.ArgumentParser()
  parser.add_argument('--dim', type = int, default = 20, help = 'dimension of test problems')
  parser.add_argument('--eps', type = float, default = 1.0e-6, help = 'attempted accuracy requirement for solver')
  parser.add_argument('--check', action = 'store_true')
  parser.add_argument('--sparse', action = 'store_true', help = 'only run sparse Jacobian tests (default: both dense and sparse)')
  args = parser.parse_args()

  if not args.check:
    parser.print_help()
    sys.exit(0)

  assert args.dim > 1

  failures = []

  def check(name, ok, detail = ''):
    print('{:<40} {}  {}'.format(name, 'PASS' if ok else 'FAIL', detail))
    if not ok:
      failures.append(name)

  def relerr(x, xref):
    return np.linalg.norm(x - xref) / (1.0 + np.linalg.norm(xref))

  def make_problem(dim, seed):
    rng = np.random.default_rng(seed)
    m = 2 * dim
    A = scis.vstack([scis.identity(dim), scis.random(m - dim, dim, density = 0.3, random_state = seed)], format = 'csr')
    D = scis.csr_matrix((np.ones(m), (np.arange(m), np.arange(m) % dim)), shape = (m, dim))
    b = rng.standard_normal(m)
    return rng, A, D, b

  def linear_residual(A, b, sparse):
    def R(x):
      return A @ x - b, (scis.csr_matrix(A) if sparse else A.toarray())
    return R

  def nonlinear_residual(A, D, b, sparse, eps = 0.3):
    def R(x):
      t = np.tanh(D @ x)
      J = A + eps * (scis.diags(1.0 - t * t) @ D)
      return A @ x - b + eps * t, (scis.csr_matrix(J) if sparse else J.toarray())
    return R

  def run_suite(sparse):
    tag = 'sparse' if sparse else 'dense'
    solver = solveSparse if sparse else solveDense
    dim = args.dim
    eps = args.eps
    tolx = 100.0 * eps

    rng, A, D, b = make_problem(dim, 1)
    Ad = A.toarray()
    w = rng.uniform(0.5, 2.0, size = 2 * dim)
    w[dim:dim + 3] = 0.0
    H = Ad.T @ (w[:, None] * Ad)
    xref = np.linalg.solve(H, Ad.T @ (w * b))

    res = solver(linear_residual(A, b, sparse), x0 = np.zeros(dim), weights = w, eta = 1.0, epstop = eps)
    lamref = 1.0e-10 * np.mean(np.diag(H))
    check(tag + ' linear unconstrained', res['converged'] and res['sparse'] == sparse and relerr(res['x'], xref) < tolx and res['iters'] <= 3 and abs(res['lam_final'] - lamref) <= 1.0e-12 * lamref, 'iters = {}'.format(res['iters']))

    res = solve(linear_residual(A, b, sparse), x0 = np.zeros(dim), weights = w, eta = 1.0, epstop = eps)
    check(tag + ' dispatcher auto-detect', res['converged'] and res['sparse'] == sparse and relerr(res['x'], xref) < tolx)

    res = solver(linear_residual(A, b, sparse), x0 = np.zeros(dim), weights = w, eta = 1.0, epstop = eps, lam = 1.0e-8, lam_mode = 'absolute')
    check(tag + ' linear absolute lam', res['converged'] and res['lam_final'] == 1.0e-8 and relerr(res['x'], xref) < tolx)

    rng, A, D, b = make_problem(dim, 2)
    Ad = A.toarray()
    C = rng.standard_normal((2, dim))
    d = C @ rng.standard_normal(dim)
    K = np.block([[Ad.T @ Ad, C.T], [C, np.zeros((2, 2))]])
    sol = np.linalg.solve(K, np.hstack((Ad.T @ b, d)))
    Cs = scis.csr_matrix(C) if sparse else C
    res = solver(linear_residual(A, b, sparse), x0 = rng.standard_normal(dim), constraints = (Cs, d), epstop = eps)
    check(tag + ' linear equality', res['converged'] and relerr(res['x'], sol[:dim]) < tolx and relerr(res['y'], sol[dim:]) < tolx and res['resC'] < tolx, 'iters = {}, criterion = {}'.format(res['iters'], res['criterion']))

    rng, A, D, b = make_problem(dim, 3)
    Rd = nonlinear_residual(A, D, b, False)
    x0 = np.zeros(dim)
    ref = least_squares(lambda x: Rd(x)[0], x0, jac = lambda x: Rd(x)[1], method = 'trf', xtol = 1.0e-15, ftol = 1.0e-15, gtol = 1.0e-15, max_nfev = 1000)
    res = solver(nonlinear_residual(A, D, b, sparse), x0 = x0, epstop = eps, kmax = 100)
    check(tag + ' nonlinear unconstrained', res['converged'] and abs(res['fx'] - ref.cost) <= tolx * (1.0 + ref.cost) and relerr(res['x'], ref.x) < tolx, 'iters = {}'.format(res['iters']))

    x0 = 3.0 * np.ones(dim)
    ref = least_squares(lambda x: Rd(x)[0], x0, jac = lambda x: Rd(x)[1], method = 'trf', xtol = 1.0e-15, ftol = 1.0e-15, gtol = 1.0e-15, max_nfev = 1000)
    res = solver(nonlinear_residual(A, D, b, sparse), x0 = x0, line_search = True, epstop = eps, kmax = 200)
    check(tag + ' nonlinear line search', res['converged'] and abs(res['fx'] - ref.cost) <= tolx * (1.0 + ref.cost) and relerr(res['x'], ref.x) < tolx, 'iters = {}'.format(res['iters']))

    C = rng.standard_normal((2, dim))
    d = C @ rng.standard_normal(dim)
    x0 = np.zeros(dim)
    cons = [{'type' : 'eq', 'fun' : lambda x: C @ x - d, 'jac' : lambda x: C}]
    ref = minimize(lambda x: _objective(Rd(x)[0], 1.0), x0, jac = lambda x: Rd(x)[1].T @ Rd(x)[0], method = 'SLSQP', constraints = cons, options = {'ftol' : 1.0e-15, 'maxiter' : 1000})
    Cs = scis.csr_matrix(C) if sparse else C
    res = solver(nonlinear_residual(A, D, b, sparse), x0 = x0, constraints = (Cs, d), epstop = eps, kmax = 100)
    check(tag + ' nonlinear equality', res['converged'] and abs(res['fx'] - ref.fun) <= tolx * (1.0 + ref.fun) and res['resC'] < tolx, 'iters = {}'.format(res['iters']))

    rng, A, D, b = make_problem(dim, 4)
    Ad = A.toarray()
    lb = -0.2 * np.ones(dim)
    ub = 0.2 * np.ones(dim)
    lb[0] = -np.inf
    ref = lsq_linear(Ad, b, bounds = (lb, ub), method = 'bvls', tol = 1.0e-12)
    res = solver(linear_residual(A, b, sparse), x0 = rng.standard_normal(dim), bounds = (lb, ub), epstop = eps, kmax = 200)
    inside = np.all(res['x'] >= lb) and np.all(res['x'] <= ub)
    check(tag + ' linear box', res['converged'] and inside and relerr(res['x'], ref.x) < tolx and np.sum(res['active']) > 0, 'iters = {}, nactive = {}'.format(res['iters'], np.sum(res['active'])))

    Rd = nonlinear_residual(A, D, b, False)
    x0 = np.clip(2.0 * rng.standard_normal(dim), lb, ub)
    refb = [(None if np.isinf(l) else l, None if np.isinf(u) else u) for l, u in zip(lb, ub)]
    ref = least_squares(lambda x: Rd(x)[0], x0, jac = lambda x: Rd(x)[1], bounds = (lb, ub), method = 'trf', xtol = 1.0e-15, ftol = 1.0e-15, gtol = 1.0e-15, max_nfev = 2000)
    res = solver(nonlinear_residual(A, D, b, sparse), x0 = x0, bounds = (lb, ub), epstop = eps, kmax = 200)
    check(tag + ' nonlinear box', res['converged'] and abs(res['fx'] - ref.cost) <= tolx * (1.0 + ref.cost), 'iters = {}, nactive = {}'.format(res['iters'], np.sum(res['active'])))

    C = rng.standard_normal((2, dim))
    d = C @ np.clip(rng.standard_normal(dim), lb, ub)
    cons = [{'type' : 'eq', 'fun' : lambda x: C @ x - d, 'jac' : lambda x: C}]
    ref = minimize(lambda x: _objective(Rd(x)[0], 1.0), x0, jac = lambda x: Rd(x)[1].T @ Rd(x)[0], method = 'SLSQP', bounds = refb, constraints = cons, options = {'ftol' : 1.0e-15, 'maxiter' : 1000})
    Cs = scis.csr_matrix(C) if sparse else C
    res = solver(nonlinear_residual(A, D, b, sparse), x0 = x0, constraints = (Cs, d), bounds = (lb, ub), epstop = eps, kmax = 200)
    inside = np.all(res['x'] >= lb) and np.all(res['x'] <= ub)
    check(tag + ' nonlinear equality and box', res['converged'] and inside and res['resC'] < tolx and abs(res['fx'] - ref.fun) <= 1.0e-5 * (1.0 + ref.fun), 'iters = {}'.format(res['iters']))

    xfix = rng.standard_normal(dim)
    res = solver(linear_residual(A, b, sparse), x0 = np.zeros(dim), bounds = (xfix, xfix), epstop = eps)
    check(tag + ' all variables fixed', res['converged'] and np.array_equal(res['x'], xfix))

    C = rng.standard_normal((2, dim))
    Cs = scis.csr_matrix(C) if sparse else C
    res = solver(linear_residual(A, b, sparse), x0 = np.zeros(dim), constraints = (Cs, C @ xfix), bounds = (xfix, xfix), epstop = eps)
    check(tag + ' all fixed with equality', res['converged'] and np.array_equal(res['x'], xfix) and res['resC'] < tolx and np.all(np.isfinite(res['y'])))

  modes = [True] if args.sparse else [False, True]
  for mode in modes:
    run_suite(mode)

  rng, A, D, b = make_problem(args.dim, 5)
  try:
    solveDense(linear_residual(A, b, True), x0 = np.zeros(args.dim))
    rejected = False
  except AssertionError:
    rejected = True
  check('solveDense rejects sparse Jacobian', rejected)

  try:
    solveSparse(linear_residual(A, b, False), x0 = np.zeros(args.dim))
    rejected = False
  except AssertionError:
    rejected = True
  check('solveSparse rejects dense Jacobian', rejected)

  print()
  if failures:
    print('{} check(s) FAILED: {}'.format(len(failures), ', '.join(failures)))
    sys.exit(1)
  print('all checks passed')
