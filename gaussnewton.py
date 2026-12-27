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
# Linear step (keyword factor, dense Jacobians only):
#
#   factor = 'normal' (default) : solve the normal equations (J'WJ + lam I) dx = -J'Wr
#                                 by KKT / direct solve. Squares the condition number.
#   factor = 'qr'               : solve the damped least-squares problem
#                                 min |W^1/2 (J dx + r)|^2 + lam |dx|^2 by QR, without
#                                 forming J'WJ. Recommended dense option.
#   factor = 'svd'              : same problem by SVD of the weighted Jacobian. Also
#                                 reports the singular values and numerical rank in
#                                 the result ('svals', 'rank'), for diagnostics.
#
# With equality constraints, the QR and SVD paths use the null-space method: the
# constraints are satisfied exactly by a particular step plus a step in the null
# space of C, and the damping acts on the full step. Multipliers y are recovered
# from the stationarity condition of the same damped problem.
#
# Square-system Newton (keyword method = 'newton'): R must return a square
# residual (r has the same size as x), and each step solves the Newton system
#
#   (J + sigma I) dx = -r
#
# with sigma = 1/tau0. The default tau0 = None gives the pure Newton step
# (sigma = 0). A finite tau0 gives pseudo-time continuation: tau starts at tau0,
# grows with the residual reduction (SER: tau <- tau * |F_k| / |F_{k+1}|, capped
# at tau_max), and is halved whenever a step fails the Armijo test on 0.5 |F|^2.
# tau0 is in absolute units, so the caller must choose it relative to the size
# of J. Weights only affect the merit function. Only the dense/sparse factor
# 'normal' applies, and lam/lam_mode are ignored. Bounds are not supported.
# Equality constraints C x = d are handled by the augmented square system
#
#   [J + sigma I, C'] [dx]   [-r    ]
#   [C,           0 ] [y ] = [d - Cx]
#
# with multipliers y returned in the result. The residual is F = [r + C'y; Cx - d],
# so convergence requires both |r + C'y| and |Cx - d| to be small. The merit
# function and the tau update use F. The initial x0 is first projected onto
# C x = d. The Gauss-Newton path is unchanged.
#
# Run basic tests like so:
#
#   python3 gaussnewton.py --check
#   python3 gaussnewton.py --check --eps 1.0e-8 --dim 50
#   python3 gaussnewton.py --check --eps 1.0e-8 --sparse
#
# https://docs.scipy.org/doc/scipy/reference/sparse.linalg.html
#

import warnings
import numpy as np
import scipy.linalg as scila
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

def _effective_lam(diagH, lam, lam_mode):
  if lam_mode == 'absolute':
    return lam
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

# Solves min |A u + c|^2 + lam |u|^2 without forming A'A.
# Returns (u, svals, rank); svals and rank are None unless factor == 'svd'.
def _damped_lstsq(A, c, lam, factor):
  nc = A.shape[1]
  if factor == 'svd':
    U, s, Vt = np.linalg.svd(A, full_matrices = False)
    tol = max(A.shape) * np.finfo(float).eps * s[0]
    keep = s > tol
    filt = np.zeros(s.size)
    filt[keep] = s[keep] / (s[keep] ** 2 + lam)
    u = -(Vt.T @ (filt * (U.T @ c)))
    return u, s, int(np.sum(keep))
  if lam == 0.0:
    return np.linalg.lstsq(A, -c, rcond = None)[0], None, None
  Q1, R1 = np.linalg.qr(A)
  M = np.vstack((R1, np.sqrt(lam) * np.eye(nc)))
  rhs = np.hstack((-(Q1.T @ c), np.zeros(nc)))
  Q2, R2 = np.linalg.qr(M)
  return scila.solve_triangular(R2, Q2.T @ rhs), None, None

# Linear step for factor 'qr' or 'svd'. Returns (dx, y, (svals, rank)).
# Unconstrained: damped least squares on the free variables.
# Constrained: null-space method. dx = dxp + Z u, with dxp the minimum-norm
# step satisfying Cf dxp = cres and Z an orthonormal null-space basis of Cf.
# dxp is orthogonal to Z, so the damping lam |dx|^2 = lam |dxp|^2 + lam |u|^2
# only penalizes u in the reduced problem.
def _ls_step(J, r, w, g, lam, C, cres, free, factor):
  n = g.size
  idx = np.flatnonzero(free)
  nf = idx.size
  dx = np.zeros(n)

  if nf == 0:
    y = None
    if C is not None:
      y = np.linalg.lstsq(C.T, -g, rcond = None)[0]
    return dx, y, (np.zeros(0), 0)

  Jf = J[:, idx]
  sw = np.sqrt(w)

  if C is None:
    dxf, svals, rank = _damped_lstsq(sw[:, None] * Jf, sw * r, lam, factor)
    dx[idx] = dxf
    return dx, None, (svals, rank)

  Cf = C[:, idx]
  Uc, sc, Vct = np.linalg.svd(Cf, full_matrices = True)
  tolc = max(Cf.shape) * np.finfo(float).eps * sc[0]
  rho = int(np.sum(sc > tolc))
  dxp = Vct[:rho].T @ ((Uc[:, :rho].T @ cres) / sc[:rho])
  Z = Vct[rho:].T

  if Z.shape[1] == 0:
    dxf = dxp
    svals, rank = np.zeros(0), 0
  else:
    u, svals, rank = _damped_lstsq(sw[:, None] * (Jf @ Z), sw * (r + Jf @ dxp), lam, factor)
    dxf = dxp + Z @ u

  rhs_y = -(Jf.T @ (w * (r + Jf @ dxf)) + lam * dxf)
  y = np.linalg.lstsq(Cf.T, rhs_y, rcond = None)[0]
  dx[idx] = dxf
  return dx, y, (svals, rank)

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

# Solves (J + sigma I) dx = -r for a square J. Returns NaNs if the solve fails.
def _newton_step(J, r, sigma, sparse):
  n = r.size
  if sparse:
    A = J.tocsc()
    if sigma > 0.0:
      A = A + sigma * scis.identity(n, format = 'csc')
    with warnings.catch_warnings():
      warnings.simplefilter('ignore', scisl.MatrixRankWarning)
      return scisl.spsolve(A, -r)
  A = J + sigma * np.eye(n)
  try:
    return np.linalg.solve(A, -r)
  except np.linalg.LinAlgError:
    return np.full(n, np.nan)

# Solves the augmented square system for (dx, y) with the primal regularization
# sigma. Unconstrained: returns (dx, empty y). Returns NaNs if the solve fails.
def _newton_kkt_step(J, r, sigma, C, cres, sparse):
  if C is None:
    return _newton_step(J, r, sigma, sparse), np.zeros(0)
  n = r.size
  m = C.shape[0]
  rhs = np.hstack((-r, cres))
  if sparse:
    A = J.tocsc()
    if sigma > 0.0:
      A = A + sigma * scis.identity(n, format = 'csc')
    K = scis.bmat([[A, C.T], [C, None]], format = 'csc')
    with warnings.catch_warnings():
      warnings.simplefilter('ignore', scisl.MatrixRankWarning)
      sol = scisl.spsolve(K, rhs)
  else:
    A = J + sigma * np.eye(n)
    Cd = C.toarray() if scis.issparse(C) else C
    K = np.block([[A, Cd.T], [Cd, np.zeros((m, m))]])
    try:
      sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
      sol = np.full(n + m, np.nan)
  return sol[:n], sol[n:]

def _newton_residuals(r, x, y, C, d):
  if C is None:
    return r, np.zeros(0)
  return r + C.T @ y, C @ x - d

def _newton_merit(Fx, Fc, w):
  return _objective(Fx, w) + 0.5 * np.sum(Fc * Fc)

# Directional derivative of the merit function along the augmented step.
def _newton_slope(Fx, Fc, w, dx, sigma):
  return -np.sum(w * Fx * Fx) - sigma * np.sum(w * Fx * dx) - np.sum(Fc * Fc)

def _maxabs(v):
  return 0.0 if v.size == 0 else np.max(np.abs(v))

# Projects x onto C x = d with the least-norm correction.
def _project_feasible(C, d, x):
  M = C @ C.T
  M = M.toarray() if scis.issparse(M) else np.asarray(M)
  z = np.linalg.lstsq(M, d - C @ x, rcond = None)[0]
  return x + np.asarray(C.T @ z).ravel()

def _newton(R, x, r, J, w, line_search, kmax, epstop, eta, verbose, sparse, tau0, tau_max, C, d):
  m = 0 if C is None else C.shape[0]
  y = np.zeros(m)
  Fx, Fc = _newton_residuals(r, x, y, C, d)
  thrR = epstop * (1.0 + np.max(np.abs(Fx)))
  thrC = 0.0 if C is None else epstop * (1.0 + np.max(np.abs(d)))
  tau = tau0
  k = 0
  isConverged = False
  criterion = None

  def evaluate(xt, yt):
    rt, Jt = R(xt)
    Fxt, Fct = _newton_residuals(rt, xt, yt, C, d)
    return rt, Jt, Fxt, Fct, _newton_merit(Fxt, Fct, w)

  while True:
    f = _newton_merit(Fx, Fc, w)
    rinf = np.max(np.abs(Fx))
    resC = _maxabs(Fc)
    cres = None if C is None else -Fc

    if verbose:
      line = 'k={} : fx = {:.6e}, res1 = {:.3e}, tau = {:.3e}'.format(k, f, rinf, np.inf if tau is None else tau)
      if C is not None:
        line += ', resC = {:.3e}'.format(resC)
      print(line)

    if rinf <= thrR and resC <= thrC:
      isConverged = True
      criterion = 'residual'
      break

    if k == kmax:
      break

    if tau is None:
      dx, ynew = _newton_kkt_step(J, r, 0.0, C, cres, sparse)
      if not np.all(np.isfinite(dx)):
        criterion = 'singular'
        break
      dy = ynew - y
      slope = _newton_slope(Fx, Fc, w, dx, 0.0)
      alpha = eta
      xt, yt = x + alpha * dx, y + alpha * dy
      rt, Jt, Fxt, Fct, ft = evaluate(xt, yt)
      if line_search and slope < 0.0:
        nback = 0
        while ft > f + 1.0e-4 * alpha * slope and nback < 30:
          alpha *= 0.5
          nback += 1
          xt, yt = x + alpha * dx, y + alpha * dy
          rt, Jt, Fxt, Fct, ft = evaluate(xt, yt)
        if ft > f + 1.0e-4 * alpha * slope:
          criterion = 'linesearch'
          break
    else:
      nback = 0
      while True:
        dx, ynew = _newton_kkt_step(J, r, 1.0 / tau, C, cres, sparse)
        dy = ynew - y
        slope = _newton_slope(Fx, Fc, w, dx, 1.0 / tau)
        if np.all(np.isfinite(dx)) and slope < 0.0:
          xt, yt = x + eta * dx, y + eta * dy
          rt, Jt, Fxt, Fct, ft = evaluate(xt, yt)
          if ft <= f + 1.0e-4 * eta * slope:
            break
        nback += 1
        if nback > 30:
          break
        tau *= 0.5
      if nback > 30:
        criterion = 'linesearch'
        break

    rold = np.linalg.norm(np.hstack((Fx, Fc)))
    rnew = np.linalg.norm(np.hstack((Fxt, Fct)))
    if tau is not None and rnew > 0.0:
      tau = min(tau_max, tau * rold / rnew)

    x = xt
    y = yt
    r = rt
    J = Jt
    Fx, Fc = Fxt, Fct
    k += 1

  return { 'iters' : k,
           'converged' : isConverged,
           'criterion' : criterion,
           'sparse' : sparse,
           'method' : 'newton',
           'factor' : None,
           'x' : x,
           'fx' : f,
           'res1' : rinf,
           'rnorm' : np.sqrt(np.sum(w * r * r)),
           'lam_final' : 0.0 if tau is None else 1.0 / tau,
           'tau_final' : np.inf if tau is None else tau,
           'y' : None if C is None else y,
           'resC' : resC,
           'active' : np.zeros(x.size, dtype = bool) }

def _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, sparse, factor, method, tau0, tau_max):
  assert callable(R)
  assert x0 is not None
  assert lam_mode in ('relative', 'absolute')
  assert factor in ('normal', 'qr', 'svd')
  assert method in ('gn', 'newton')
  assert lam >= 0.0
  assert 0.0 < eta <= 1.0
  if method == 'newton':
    assert bounds is None, 'method = newton does not support bounds'
    assert factor == 'normal', 'method = newton does not use factor'
    assert tau0 is None or tau0 > 0.0
    assert tau_max > 0.0
  else:
    assert tau0 is None, 'tau0 requires method = newton'

  x = np.array(x0, dtype = float).ravel()
  assert np.all(np.isfinite(x))
  nx = x.size

  lb, ub = _make_bounds(bounds, nx)
  x = np.clip(x, lb, ub)
  fixedVars = lb == ub

  if method == 'newton' and constraints is not None:
    Cp, dp = _make_constraints(constraints, nx, scis.issparse(constraints[0]))
    x = _project_feasible(Cp, dp, x)

  r, J = R(x)
  assert isinstance(r, np.ndarray) and r.ndim == 1
  assert np.all(np.isfinite(r))
  nr = r.size

  useSparse = scis.issparse(J)
  if sparse is not None:
    assert useSparse == sparse, 'Jacobian sparsity does not match the requested solver'
  if factor != 'normal':
    assert not useSparse, 'factor = {} requires a dense Jacobian'.format(factor)
  assert J.shape == (nr, nx)

  w = np.ones(nr) if weights is None else np.array(weights, dtype = float).ravel()
  assert w.shape == (nr, ) and np.all(np.isfinite(w)) and np.all(w >= 0.0)

  C, d = _make_constraints(constraints, nx, useSparse)

  if method == 'newton':
    assert nr == nx, 'method = newton requires a square residual'
    return _newton(R, x, r, J, w, line_search, kmax, epstop, eta, verbose, useSparse, tau0, tau_max, C, d)

  W = fixedVars.copy()
  k = 0
  isConverged = False
  criterion = None
  while True:
    f = _objective(r, w)
    if factor == 'normal':
      g, H = _normal_eqs(J, r, w)
      diagH = H.diagonal() if useSparse else np.diag(H)
    else:
      g = J.T @ (w * r)
      diagH = np.sum(w[:, None] * J * J, axis = 0)
    lam_eff = _effective_lam(diagH, lam, lam_mode)
    cres = None if C is None else d - C @ x

    released = False
    while True:
      if factor == 'normal':
        dx, y = _kkt_step(H, g, lam_eff, C, cres, ~W, useSparse)
        lin = None
      else:
        dx, y, lin = _ls_step(J, r, w, g, lam_eff, C, cres, ~W, factor)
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

  out = { 'iters' : k,
          'converged' : isConverged,
          'criterion' : criterion,
          'sparse' : useSparse,
          'method' : 'gn',
          'tau_final' : None,
          'factor' : factor,
          'x' : x,
          'fx' : f,
          'res1' : res1,
          'rnorm' : np.sqrt(np.sum(w * r * r)),
          'lam_final' : lam_eff,
          'y' : y,
          'resC' : resC,
          'active' : W.copy() }
  if factor == 'svd':
    out['svals'] = lin[0]
    out['rank'] = lin[1]
  return out

#
# Automatic simple common interface
#
def solve(R, x0 = None, weights = None, constraints = None, bounds = None, lam = 1.0e-10, lam_mode = 'relative', line_search = False, kmax = 50, epstop = 1.0e-6, eta = 0.95, verbose = False, factor = 'normal', method = 'gn', tau0 = None, tau_max = 1.0e10):
  return _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, None, factor, method, tau0, tau_max)

def solveDense(R, x0 = None, weights = None, constraints = None, bounds = None, lam = 1.0e-10, lam_mode = 'relative', line_search = False, kmax = 50, epstop = 1.0e-6, eta = 0.95, verbose = False, factor = 'normal', method = 'gn', tau0 = None, tau_max = 1.0e10):
  return _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, False, factor, method, tau0, tau_max)

def solveSparse(R, x0 = None, weights = None, constraints = None, bounds = None, lam = 1.0e-10, lam_mode = 'relative', line_search = False, kmax = 50, epstop = 1.0e-6, eta = 0.95, verbose = False, factor = 'normal', method = 'gn', tau0 = None, tau_max = 1.0e10):
  return _gauss_newton(R, x0, weights, constraints, bounds, lam, lam_mode, line_search, kmax, epstop, eta, verbose, True, factor, method, tau0, tau_max)

# BEGIN TEST/MAIN CODE

if __name__ == '__main__':

  import argparse
  import sys
  from scipy.optimize import least_squares, lsq_linear, minimize, root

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

  def run_suite(sparse, factor = 'normal'):
    tag = 'sparse' if sparse else 'dense'
    if not sparse and factor != 'normal':
      tag = tag + '-' + factor
    solver = solveSparse if sparse else (lambda R, **kw: solveDense(R, factor = factor, **kw))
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

  def run_newton_suite(sparse):
    tag = 'newton-sparse' if sparse else 'newton-dense'
    solver = (lambda R, **kw: solveSparse(R, method = 'newton', **kw)) if sparse else (lambda R, **kw: solveDense(R, method = 'newton', **kw))
    dim = args.dim
    eps = args.eps
    tolx = 100.0 * eps

    rng = np.random.default_rng(11)
    A = rng.standard_normal((dim, dim)) + dim * np.eye(dim)
    b = rng.standard_normal(dim)

    def square_linear(A, b):
      def R(x):
        return A @ x - b, (scis.csr_matrix(A) if sparse else A)
      return R

    res = solver(square_linear(A, b), x0 = np.zeros(dim), eta = 1.0, epstop = eps)
    xref = np.linalg.solve(A, b)
    check(tag + ' linear one step', res['converged'] and res['method'] == 'newton' and res['sparse'] == sparse and relerr(res['x'], xref) < tolx and res['iters'] == 1, 'iters = {}'.format(res['iters']))

    Asp = scis.csr_matrix(dim * scis.identity(dim) + scis.random(dim, dim, density = 0.1, random_state = 12))
    B = scis.csr_matrix(scis.random(dim, dim, density = 0.2, random_state = 13))
    b = rng.standard_normal(dim)
    epsn = 3.0

    def nonlinear_square(x):
      t = np.tanh(B @ x)
      J = Asp + epsn * (scis.diags(1.0 - t * t) @ B)
      return Asp @ x - b + epsn * t, (scis.csr_matrix(J) if sparse else J.toarray())

    x0 = np.zeros(dim)
    ref = root(lambda x: nonlinear_square(x)[0], x0, jac = lambda x: scis.csr_matrix(nonlinear_square(x)[1]).toarray(), method = 'hybr', tol = 1.0e-14)
    res = solver(nonlinear_square, x0 = x0, epstop = eps, kmax = 100)
    check(tag + ' nonlinear', np.max(np.abs(ref.fun)) < tolx and res['converged'] and relerr(res['x'], ref.x) < tolx, 'iters = {}'.format(res['iters']))

    def atan_residual(x):
      if sparse:
        return np.arctan(x), scis.diags(1.0 / (1.0 + x * x))
      return np.arctan(x), np.diag(1.0 / (1.0 + x * x))

    x0 = 2.0 * np.ones(dim)
    res = solver(atan_residual, x0 = x0, kmax = 8, epstop = eps)
    check(tag + ' atan pure newton fails from x0 = 2', not res['converged'], 'criterion = {}'.format(res['criterion']))

    res = solver(atan_residual, x0 = x0, line_search = True, kmax = 200, epstop = eps)
    check(tag + ' atan pure newton with line search', res['converged'] and relerr(res['x'], np.zeros(dim)) < tolx, 'iters = {}'.format(res['iters']))

    res = solver(atan_residual, x0 = x0, tau0 = 1.0, kmax = 200, epstop = eps)
    check(tag + ' atan pseudo-time converges', res['converged'] and relerr(res['x'], np.zeros(dim)) < tolx, 'iters = {}, tau = {:.3e}'.format(res['iters'], res['tau_final']))

    pure = solver(nonlinear_square, x0 = x0 * 0.0, epstop = eps, kmax = 100)
    big = solver(nonlinear_square, x0 = x0 * 0.0, tau0 = 1.0e14, tau_max = 1.0e20, epstop = eps, kmax = 100)
    check(tag + ' huge tau0 matches pure newton', pure['converged'] and big['converged'] and big['iters'] == pure['iters'] and relerr(big['x'], pure['x']) < tolx, 'iters = {}'.format(big['iters']))

    pt = solver(nonlinear_square, x0 = x0 * 0.0, tau0 = 1.0, epstop = eps, kmax = 100)
    check(tag + ' pseudo-time nonlinear root', pt['converged'] and relerr(pt['x'], ref.x) < tolx, 'iters = {}, tau = {:.3e}'.format(pt['iters'], pt['tau_final']))

    rc = np.random.default_rng(21)
    Ac = rc.standard_normal((dim, dim)) + dim * np.eye(dim)
    bc = rc.standard_normal(dim)
    Cd = rc.standard_normal((2, dim))
    dc = Cd @ rc.standard_normal(dim)
    Cc = scis.csr_matrix(Cd) if sparse else Cd
    sol = np.linalg.solve(np.block([[Ac, Cd.T], [Cd, np.zeros((2, 2))]]), np.hstack((bc, dc)))

    res = solver(square_linear(Ac, bc), x0 = rc.standard_normal(dim), constraints = (Cc, dc), eta = 1.0, epstop = eps)
    check(tag + ' linear equality one step', res['converged'] and res['iters'] == 1 and relerr(res['x'], sol[:dim]) < tolx and relerr(res['y'], sol[dim:]) < tolx and res['resC'] < tolx, 'iters = {}'.format(res['iters']))

    epsc = 3.0
    Bc = scis.csr_matrix(scis.random(dim, dim, density = 0.2, random_state = 31))
    Asc = scis.csr_matrix(dim * scis.identity(dim) + scis.random(dim, dim, density = 0.1, random_state = 32))
    bn = rc.standard_normal(dim)

    def nonlinear_constrained(x):
      t = np.tanh(Bc @ x)
      J = Asc + epsc * (scis.diags(1.0 - t * t) @ Bc)
      return Asc @ x - bn + epsc * t, (scis.csr_matrix(J) if sparse else J.toarray())

    def augmented_root(z):
      x, y = z[:dim], z[dim:]
      r, J = nonlinear_constrained(x)
      Jd = scis.csr_matrix(J).toarray()
      return np.hstack((r + Cd.T @ y, Cd @ x - dc)), np.block([[Jd, Cd.T], [Cd, np.zeros((2, 2))]])

    ref = root(lambda z: augmented_root(z)[0], np.zeros(dim + 2), jac = lambda z: augmented_root(z)[1], method = 'hybr', tol = 1.0e-14)
    refok = np.max(np.abs(ref.fun)) < tolx

    res = solver(nonlinear_constrained, x0 = np.zeros(dim), constraints = (Cc, dc), tau0 = 1.0, epstop = eps, kmax = 200)
    check(tag + ' nonlinear equality pseudo-time', refok and res['converged'] and relerr(res['x'], ref.x[:dim]) < tolx and relerr(res['y'], ref.x[dim:]) < tolx and res['resC'] < tolx, 'iters = {}, tau = {:.3e}'.format(res['iters'], res['tau_final']))

    res = solver(nonlinear_constrained, x0 = np.zeros(dim), constraints = (Cc, dc), line_search = True, epstop = eps, kmax = 200)
    check(tag + ' nonlinear equality pure newton with line search', refok and res['converged'] and relerr(res['x'], ref.x[:dim]) < tolx and res['resC'] < tolx, 'iters = {}'.format(res['iters']))

    res = solve(nonlinear_constrained, x0 = np.zeros(dim), constraints = (Cc, dc), method = 'newton', tau0 = 1.0, epstop = eps, kmax = 200)
    check(tag + ' nonlinear equality via dispatcher', refok and res['converged'] and relerr(res['x'], ref.x[:dim]) < tolx and res['sparse'] == sparse)

    x0 = 5.0 * rc.standard_normal(dim)
    res = solver(nonlinear_constrained, x0 = x0, constraints = (Cc, dc), kmax = 0, epstop = eps)
    check(tag + ' initial point projected onto constraints', res['iters'] == 0 and res['resC'] < tolx and not np.allclose(res['x'], x0), 'resC = {:.3e}'.format(res['resC']))

    res = solver(nonlinear_constrained, x0 = x0, constraints = (Cc, dc), tau0 = 1.0, epstop = eps, kmax = 200)
    check(tag + ' infeasible start converges', refok and res['converged'] and relerr(res['x'], ref.x[:dim]) < tolx, 'iters = {}'.format(res['iters']))

    res = solver(nonlinear_constrained, x0 = np.zeros(dim), constraints = (Cc, dc), tau0 = 1.0e14, tau_max = 1.0e20, epstop = eps, kmax = 200)
    pure = solver(nonlinear_constrained, x0 = np.zeros(dim), constraints = (Cc, dc), epstop = eps, kmax = 200)
    check(tag + ' constrained huge tau0 matches pure newton', pure['converged'] and res['converged'] and res['iters'] == pure['iters'] and relerr(res['x'], pure['x']) < tolx, 'iters = {}'.format(res['iters']))

  if args.sparse:
    run_suite(True)
    run_newton_suite(True)
  else:
    run_suite(False, 'normal')
    run_suite(False, 'qr')
    run_suite(False, 'svd')
    run_suite(True)
    run_newton_suite(False)
    run_newton_suite(True)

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

  def rejects(fn):
    try:
      fn()
      return False
    except AssertionError:
      return True

  rng, A, D, b = make_problem(args.dim, 6)
  check('solveDense rejects unknown factor', rejects(lambda: solveDense(linear_residual(A, b, False), x0 = np.zeros(args.dim), factor = 'lu')))
  check('solveDense rejects factor on sparse Jacobian', rejects(lambda: solveDense(linear_residual(A, b, True), x0 = np.zeros(args.dim), factor = 'qr')))
  check('solveSparse rejects factor qr', rejects(lambda: solveSparse(linear_residual(A, b, True), x0 = np.zeros(args.dim), factor = 'qr')))

  n = args.dim
  Asq = rng.standard_normal((n, n)) + n * np.eye(n)
  bsq = rng.standard_normal(n)
  Rsq = lambda x: (Asq @ x - bsq, Asq)
  Cn = rng.standard_normal((1, n))
  check('newton rejects non-square residual', rejects(lambda: solveDense(linear_residual(A, b, False), x0 = np.zeros(n), method = 'newton')))
  res = solveDense(Rsq, x0 = np.zeros(n), method = 'newton', constraints = (Cn, np.zeros(1)))
  check('newton accepts equality constraints', res['converged'] and res['resC'] < 100.0 * args.eps and np.all(np.isfinite(res['y'])))
  check('newton rejects constraints of wrong width', rejects(lambda: solveDense(Rsq, x0 = np.zeros(n), method = 'newton', constraints = (rng.standard_normal((1, n + 1)), np.zeros(1)))))
  check('newton rejects bounds', rejects(lambda: solveDense(Rsq, x0 = np.zeros(n), method = 'newton', bounds = (-1.0, 1.0))))
  check('newton rejects factor qr', rejects(lambda: solveDense(Rsq, x0 = np.zeros(n), method = 'newton', factor = 'qr')))
  check('newton rejects tau0 <= 0', rejects(lambda: solveDense(Rsq, x0 = np.zeros(n), method = 'newton', tau0 = 0.0)))
  check('gn rejects tau0', rejects(lambda: solveDense(Rsq, x0 = np.zeros(n), tau0 = 1.0)))
  check('unknown method rejected', rejects(lambda: solve(Rsq, x0 = np.zeros(n), method = 'bfgs')))

  n = args.dim
  rng = np.random.default_rng(7)
  U, _ = np.linalg.qr(rng.standard_normal((2 * n, n)))
  V, _ = np.linalg.qr(rng.standard_normal((n, n)))
  s = np.logspace(0.0, -6.0, n)
  Jill = U @ np.diag(s) @ V.T
  bill = rng.standard_normal(2 * n)
  xill = np.linalg.lstsq(Jill, bill, rcond = None)[0]
  Rill = lambda x: (Jill @ x - bill, Jill)
  errs = {}
  for f in ['normal', 'qr', 'svd']:
    res = solveDense(Rill, x0 = np.zeros(n), eta = 1.0, epstop = 1.0e-8, kmax = 20, lam = 1.0e-24, lam_mode = 'absolute', factor = f)
    errs[f] = relerr(res['x'], xill)
  check('dense-qr/svd accuracy on cond 1e6', errs['qr'] < 1.0e-8 and errs['svd'] < 1.0e-8 and errs['normal'] > errs['qr'], 'relerr normal = {:.2e}, qr = {:.2e}, svd = {:.2e}'.format(errs['normal'], errs['qr'], errs['svd']))

  m = max(n // 2, 2)
  Jw = rng.standard_normal((m, n))
  bw = rng.standard_normal(m)
  xw = np.linalg.lstsq(Jw, bw, rcond = None)[0]
  Rw = lambda x: (Jw @ x - bw, Jw)
  for f in ['qr', 'svd']:
    res = solveDense(Rw, x0 = np.zeros(n), eta = 1.0, epstop = 1.0e-8, kmax = 50, factor = f)
    check('dense-' + f + ' wide Jacobian, damped', res['converged'] and relerr(res['x'], xw) < 1.0e-6, 'iters = {}'.format(res['iters']))

  Ar = rng.standard_normal((2 * n, n - 1))
  Jr = np.hstack((Ar, Ar[:, :1]))
  br = rng.standard_normal(2 * n)
  xr = np.linalg.lstsq(Jr, br, rcond = None)[0]
  Rr = lambda x: (Jr @ x - br, Jr)
  for f in ['qr', 'svd']:
    res = solveDense(Rr, x0 = np.zeros(n), eta = 1.0, epstop = 1.0e-8, kmax = 50, lam = 0.0, lam_mode = 'absolute', factor = f)
    ok = res['converged'] and relerr(res['x'], xr) < 1.0e-8
    if f == 'svd':
      sv = np.linalg.svd(Jr, compute_uv = False)
      ok = ok and res['rank'] == n - 1 and res['svals'].size == n and np.allclose(res['svals'], sv, rtol = 1.0e-8, atol = 1.0e-12)
    check('dense-' + f + ' rank-deficient, lam = 0', ok, 'iters = {}'.format(res['iters']))

  rng, A, D, b = make_problem(args.dim, 2)
  Ad = A.toarray()
  C = rng.standard_normal((2, args.dim))
  d = C @ rng.standard_normal(args.dim)
  K = np.block([[Ad.T @ Ad, C.T], [C, np.zeros((2, 2))]])
  sol = np.linalg.solve(K, np.hstack((Ad.T @ b, d)))
  Cdup = np.vstack((C, C[:1]))
  ddup = np.hstack((d, d[:1]))
  for f in ['qr', 'svd']:
    res = solveDense(linear_residual(A, b, False), x0 = rng.standard_normal(args.dim), constraints = (Cdup, ddup), epstop = args.eps, factor = f)
    check('dense-' + f + ' duplicated constraint row', res['converged'] and relerr(res['x'], sol[:args.dim]) < 100.0 * args.eps and res['resC'] < 100.0 * args.eps)

  dinc = np.hstack((d, d[:1] + 1.0))
  for f in ['qr', 'svd']:
    res = solveDense(linear_residual(A, b, False), x0 = np.zeros(args.dim), constraints = (Cdup, dinc), kmax = 10, factor = f)
    check('dense-' + f + ' inconsistent constraints reported', (not res['converged']) and res['resC'] > 0.1, 'resC = {:.3e}'.format(res['resC']))

  res = solve(linear_residual(A, b, False), x0 = np.zeros(args.dim), eta = 1.0, epstop = args.eps, factor = 'svd')
  xls = np.linalg.lstsq(Ad, b, rcond = None)[0]
  check('dispatcher factor = svd', res['converged'] and res['factor'] == 'svd' and relerr(res['x'], xls) < 100.0 * args.eps)

  print()
  if failures:
    print('{} check(s) FAILED: {}'.format(len(failures), ', '.join(failures)))
    sys.exit(1)
  print('all checks passed')
