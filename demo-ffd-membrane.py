"""
Demo: inflated soap film on a wire frame, found by constrained energy
minimization over a free-form deformation (FFD) of a flat reference square.

    python3 demo-ffd-membrane.py                                   (volume mode, cosine wire)
    python3 demo-ffd-membrane.py --mode pressure --wire constant --level 0 --pressure 1.0
    python3 demo-ffd-membrane.py --mode pressure --wire cosine --amp 0.08 --pressure 2.0
    python3 demo-ffd-membrane.py --check                           (validation tests only)
    python3 demo-ffd-membrane.py --n-ctrl 12 --m 100 --show

PHYSICAL SYSTEM (nondimensional, surface tension gamma = 1)
  A soap film spanning a closed wire frame over the unit square. The film is a
  graph h(x, y) above the flat reference square, and h = w(x, y) on the boundary,
  where w is the wire height. The film minimizes surface area minus pressure-volume
  work:

    E[h] = int sqrt(1 + |grad h|^2) dA - p int h dA

  Stationarity gives the Laplace-Young law

    -div(grad h / sqrt(1 + |grad h|^2)) = p,

  i.e. 2 gamma H = p, with H the mean curvature of the film. Linearized, this is
  the Poisson equation -Laplacian h = p.

  Loading modes:
    pressure: p is prescribed, and the film bulges to the volume that balances it.
    volume:   the enclosed volume V = int h dA is prescribed instead. The volume
              constraint makes p a Lagrange multiplier, so the pressure is an output
              and the gas amount is the input.

  Wire options:
    constant: the frame sits at a fixed level h = z0.
    cosine:   w = amp (cos 2 pi x - cos 2 pi y), a bent frame with zero mean.

SOLUTION FORMULATION
  Free-form deformation: h(x, y) = sum_k B_k(x, y) c_k, a tensor product of clamped
  cubic B-splines on an n_ctrl x n_ctrl lattice. The film boundary depends only on
  the boundary control points, so these are least-squares fitted to the wire. The
  interior control points c_free are the unknowns.

  Energy: integrated by midpoint quadrature on an M x M grid. The gradient and
  Hessian in c are closed-form, built from the basis derivative matrices Bx and By.

  Convexity: c -> grad h is linear, and sqrt(1 + |q|^2) is convex in q, so E is
  convex in c. The equilibrium is the unique global minimum.

  Volume mode: minimize E(c) subject to the linear constraint sum_i w_i h_i = V,
  solved as an equality-constrained Newton problem (ipmlineq.solveDenseOrSparseOnlyEq).
  The Lagrange multiplier y satisfies p = -y.
  Pressure mode: minimize E(c) with p in the energy (ipmlineq.solveDenseOrSparseUnc).

  Continuation: both solvers are plain Newton iterations without line search. The
  wire and the load are ramped from zero in 5 steps, and each step starts from the
  previous solution.

  Checks reported: the Laplace-law residual |-div(grad h / s) - p| at quadrature
  points, with the central-band mean as the pressure estimate, and the gradient and
  volume residuals at convergence.

VALIDATION (--check)
  1. Gradient and Hessian against finite differences (about 1e-10).
  2. Linear minimal-surface limit: wire eps (x^2 - y^2) at zero volume gives p = 0
     and h close to the harmonic solution, with error about 0.09 eps^3 for
     eps = 0.1 to 0.2.
  3. Linearized Laplace-Young: flat wire, centre deflection matches the Poisson
     series to 1e-5 at p = 0.01 and 2e-4 at p = 0.1.
  4. Constant-level invariance: the film on level z0 equals the level-zero film
     shifted by z0, to 3e-9 (pressure mode).
  5. Mesh study: the multiplier pressure changes by 4e-4, then 2e-4, as n_ctrl
     goes from 8 to 12.

KNOWN LIMITATIONS
  Graph representation: the film must stay a graph, so the slope |grad h| must stay
  well below about 1. Vertical film portions and folds cannot be represented.
  The slopes were not measured directly. From the deflections (centre height 0.29
  at pressure 3 on a unit square), the film is estimated to reach slopes of about
  0.6 to 1 there, which is near the upper limit of validity. The cosine wire at
  pressure 2 is already steep near the edges.

  Nonlinear range: the only analytic nonlinear check is the small-amplitude limit.
  At larger loads the result is validated against the mesh study, not an exact
  solution. The centre deflection at p = 3 is 30% above linear theory, which is
  physical softening from the 1/sqrt(1 + |grad h|^2) tension factor.

  Solver: plain Newton without line search, so large loads need the ramp. The ramp
  has a fixed 5 steps, and convergence is not guaranteed for larger loads or steeper
  wires.

  Boundary: the boundary control points are fitted to the wire, not solved for. The
  wire is therefore enforced in the least-squares sense only, and the film has no
  boundary layer resolution (see the edge accuracy note).

  Edge accuracy: with fixed boundary control points, the cubic spline resolves the
  curvature of the film poorly in the cells within about 0.1 of the edge. The
  pointwise Laplace residual is therefore not small there. Central-band means are
  accurate: at p of about 0.4 the deviation is 5% in the band 0.2 to 0.8, and the
  mean pressure is accurate to about 1% in all cases tested. The pointwise residual
  converges slowly with n_ctrl, from 0.47 to 0.12 at p = 3 (constant wire). It is
  largest for steep edge slopes: 0.30 at p = 2 with the cosine wire. The Laplace
  figure shows knot-line stripes and an edge ring. These are discretization
  artifacts, not physics. Freeing the boundary control points, or refining near the
  edges, would fix this.

  Linear limit: the error/eps^3 ratio shows a discretization floor of about 3e-5
  at eps = 0.05. This has not been traced.

  Volume mode: the gas law is not modelled. The prescribed volume is an input.

  Frame: the frame is planar (a square in x, y). The wire only sets the boundary
  height, so a three-dimensional wire is not represented.
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline

import ipmlineq

DEGREE = 3
AMP = 0.08
LEVEL = 0.0
VOLUME = 0.02
PRESSURE = 1.0
STEPS = 5
EPSTOP = 1.0e-8
KMAX = 100

def wire_cosine(amp):
  return lambda x, y: amp * (np.cos(2.0 * np.pi * x) - np.cos(2.0 * np.pi * y))

def wire_constant(level):
  return lambda x, y: level + 0.0 * x

class Basis:

  def __init__(self, nc):
    self.nc = nc
    t = np.concatenate((np.zeros(DEGREE + 1), np.linspace(0.0, 1.0, nc - DEGREE + 1)[1:-1], np.ones(DEGREE + 1)))
    self.spl = BSpline(t, np.eye(nc), DEGREE)
    ii, jj = np.meshgrid(np.arange(nc), np.arange(nc), indexing = 'ij')
    bnd = ((ii == 0) | (ii == nc - 1) | (jj == 0) | (jj == nc - 1)).ravel()
    self.bdy = np.flatnonzero(bnd)
    self.free = np.flatnonzero(~bnd)

  def tensor(self, xs, ys, dx = 0, dy = 0):
    Bx = self.spl(xs, nu = dx)
    By = self.spl(ys, nu = dy)
    return (Bx[:, :, None] * By[:, None, :]).reshape(xs.size, -1)

class Membrane:

  def __init__(self, nc, m, wire):
    self.basis = Basis(nc)
    b = self.basis
    self.m = m
    xg = (np.arange(m) + 0.5) / m
    X = np.repeat(xg, m)
    Y = np.tile(xg, m)
    self.pts = (X, Y)
    self.w = np.full(m * m, 1.0 / (m * m))
    self.B = b.tensor(X, Y)
    self.Bx = b.tensor(X, Y, 1, 0)
    self.By = b.tensor(X, Y, 0, 1)
    self.Bxx = b.tensor(X, Y, 2, 0)
    self.Byy = b.tensor(X, Y, 0, 2)
    self.Bxy = b.tensor(X, Y, 1, 1)

    s = np.linspace(0.0, 1.0, 4 * nc + 1)
    z, o = np.zeros_like(s), np.ones_like(s)
    Ex = np.concatenate((z, o, s, s))
    Ey = np.concatenate((s, s, z, o))
    Ae = b.tensor(Ex, Ey)
    assert np.max(np.abs(Ae[:, b.free])) < 1.0e-12
    cb = np.zeros(nc * nc)
    cb[b.bdy] = np.linalg.lstsq(Ae[:, b.bdy], wire(Ex, Ey), rcond = None)[0]
    self.cb_unit = cb
    self.set_volume_load(1.0, 0.0)

  def set_volume_load(self, scale, volume):
    self.mode = 'volume'
    self.pressure = 0.0
    self.cb = scale * self.cb_unit
    wB = self.w @ self.B
    self.C = wB[self.basis.free][None, :]
    self.d = np.array([volume - wB @ self.cb])

  def set_pressure_load(self, scale, pressure):
    self.mode = 'pressure'
    self.pressure = pressure
    self.cb = scale * self.cb_unit

  def full(self, cf):
    c = self.cb.copy()
    c[self.basis.free] = cf
    return c

  def energy(self, cf):
    c = self.full(cf)
    w, p = self.w, self.pressure
    qx = self.Bx @ c
    qy = self.By @ c
    h = self.B @ c
    s = np.sqrt(1.0 + qx * qx + qy * qy)
    val = float(np.sum(w * s) - p * np.sum(w * h))
    g = self.Bx.T @ (w * qx / s) + self.By.T @ (w * qy / s) - p * (self.B.T @ w)
    axx = w * (1.0 / s - qx * qx / s ** 3)
    ayy = w * (1.0 / s - qy * qy / s ** 3)
    axy = -w * qx * qy / s ** 3
    H = (self.Bx * axx[:, None]).T @ self.Bx + (self.By * ayy[:, None]).T @ self.By \
      + (self.Bx * axy[:, None]).T @ self.By + (self.By * axy[:, None]).T @ self.Bx
    f = self.basis.free
    return val, g[f], H[np.ix_(f, f)]

  def solve(self, x0, y0 = None):
    if self.mode == 'volume':
      return ipmlineq.solveDenseOrSparseOnlyEq(self.energy, self.C, self.d, x0 = x0, y0 = y0, kmax = KMAX, epstop = EPSTOP)
    return ipmlineq.solveDenseOrSparseUnc(self.energy, x0 = x0, kmax = KMAX, epstop = EPSTOP)

  def evaluate(self, cf, xs, ys):
    return self.basis.tensor(xs, ys) @ self.full(cf)

  def volume(self, cf):
    return float(self.w @ (self.B @ self.full(cf)))

  def laplace_pressure(self, cf):
    c = self.full(cf)
    hx = self.Bx @ c
    hy = self.By @ c
    hxx = self.Bxx @ c
    hyy = self.Byy @ c
    hxy = self.Bxy @ c
    s = np.sqrt(1.0 + hx * hx + hy * hy)
    div = (hxx + hyy) / s - (hx * (hx * hxx + hy * hxy) + hy * (hx * hxy + hy * hyy)) / s ** 3
    return -div

  def interior(self):
    X, Y = self.pts
    return (X > 0.2) & (X < 0.8) & (Y > 0.2) & (Y < 0.8)

  def row(self, t, cf, res, p):
    lap = self.laplace_pressure(cf)[self.interior()]
    return { 't' : t, 'p' : p, 'iters' : res['iters'], 'converged' : res['converged'],
             'res1' : res['res1'], 'energy' : res['fx'], 'vol' : self.volume(cf),
             'hc' : float(self.evaluate(cf, np.array([0.5]), np.array([0.5]))[0]),
             'hmax' : float(np.max(self.B @ self.full(cf))), 'lap_mean' : np.mean(lap),
             'lap_dev' : np.max(np.abs(lap - p)), 'cf' : cf }

def volume_ramp(mem, volume, steps):
  cf = np.zeros(mem.basis.free.size)
  y = None
  rows = []
  for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
    mem.set_volume_load(t, t * volume)
    res = mem.solve(cf, y)
    cf, y = res['x'], res['y']
    r = mem.row(t, cf, res, -y[0])
    r['res2'] = res['res2']
    rows.append(r)
  return rows

def pressure_ramp(mem, pressure, steps):
  cf = np.zeros(mem.basis.free.size)
  rows = []
  for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
    mem.set_pressure_load(t, t * pressure)
    res = mem.solve(cf)
    cf = res['x']
    rows.append(mem.row(t, cf, res, t * pressure))
  return rows

def print_ramp(rows, mode):
  if mode == 'volume':
    print('{:>6} {:>9} {:>6} {:>5} {:>11} {:>11} {:>10} {:>12} {:>12} {:>12}'.format(
      't', 'volume', 'iters', 'conv', '|grad L|', '|volume|', 'p (mult)', 'p (Laplace)', '|dev| max', 'energy'))
    for r in rows:
      print('{:>6.2f} {:>9.5f} {:>6d} {:>5} {:>11.2e} {:>11.2e} {:>10.5f} {:>12.5f} {:>12.2e} {:>12.6f}'.format(
        r['t'], r['vol'], r['iters'], 'yes' if r['converged'] else 'NO', r['res1'], r['res2'], r['p'], r['lap_mean'], r['lap_dev'], r['energy']))
  else:
    print('{:>6} {:>9} {:>9} {:>6} {:>5} {:>11} {:>12} {:>12} {:>12}'.format(
      't', 'p', 'volume', 'iters', 'conv', '|grad|', 'h(centre)', 'max h', '|dev| max'))
    for r in rows:
      print('{:>6.2f} {:>9.5f} {:>9.5f} {:>6d} {:>5} {:>11.2e} {:>12.6f} {:>12.6f} {:>12.2e}'.format(
        r['t'], r['p'], r['vol'], r['iters'], 'yes' if r['converged'] else 'NO', r['res1'], r['hc'], r['hmax'], r['lap_dev']))

def series_unit_square(x, y, nmax = 199):
  total = 0.0
  for m in range(1, nmax + 1, 2):
    for n in range(1, nmax + 1, 2):
      total += 16.0 / (np.pi ** 4 * m * n * (m * m + n * n)) * np.sin(m * np.pi * x) * np.sin(n * np.pi * y)
  return total

def check_derivatives():
  rng = np.random.default_rng(1)
  mem = Membrane(6, 20, wire_cosine(AMP))
  mem.set_pressure_load(1.0, 0.7)
  cf = 0.05 * rng.standard_normal(mem.basis.free.size)
  _, g, H = mem.energy(cf)
  step = 1.0e-6
  gfd = np.zeros_like(g)
  Hfd = np.zeros_like(H)
  for k in range(cf.size):
    e = np.zeros(cf.size)
    e[k] = step
    fp, gp, _ = mem.energy(cf + e)
    fm, gm, _ = mem.energy(cf - e)
    gfd[k] = (fp - fm) / (2.0 * step)
    Hfd[:, k] = (gp - gm) / (2.0 * step)
  eg = np.max(np.abs(g - gfd)) / (1.0 + np.max(np.abs(g)))
  eH = np.max(np.abs(H - Hfd)) / (1.0 + np.max(np.abs(H)))
  return eg, eH

def check_linear_limit():
  rows = []
  for eps in (0.2, 0.1, 0.05):
    mem = Membrane(10, 60, lambda x, y, e = eps: e * (x * x - y * y))
    cf = np.zeros(mem.basis.free.size)
    y = None
    for t in (0.25, 0.5, 0.75, 1.0):
      mem.set_volume_load(t, 0.0)
      res = mem.solve(cf, y)
      cf, y = res['x'], res['y']
    X, Y = mem.pts
    err = np.max(np.abs(mem.B @ mem.full(cf) - eps * (X * X - Y * Y)))
    rows.append((eps, res['converged'], res['iters'], -y[0], err, err / eps ** 3))
  return rows

def check_linearized_pressure(p):
  mem = Membrane(10, 60, wire_cosine(0.0))
  mem.set_pressure_load(1.0, p)
  res = mem.solve(np.zeros(mem.basis.free.size))
  h_mid = mem.evaluate(res['x'], np.array([0.5]), np.array([0.5]))[0]
  h_ref = p * series_unit_square(0.5, 0.5)
  return res['converged'], res['iters'], h_mid, h_ref

def check_level_invariance(level, p):
  m0 = Membrane(10, 60, wire_constant(0.0))
  m1 = Membrane(10, 60, wire_constant(level))
  rows0 = pressure_ramp(m0, p, STEPS)
  rows1 = pressure_ramp(m1, p, STEPS)
  h0 = m0.B @ m0.full(rows0[-1]['cf'])
  h1 = m1.B @ m1.full(rows1[-1]['cf'])
  return np.max(np.abs(h1 - level - h0)), rows0[-1]['hc'], rows1[-1]['hc'] - level

def check_mesh(amp, volume, nc_list, m):
  rows = []
  for nc in nc_list:
    mem = Membrane(nc, m, wire_cosine(amp))
    rows.append((nc, volume_ramp(mem, volume, STEPS)[-1]))
  return rows

def run_checks():
  print('--- derivative check (pressure mode, random point) ---')
  eg, eH = check_derivatives()
  print('max rel error gradient: {:.2e}   Hessian: {:.2e}'.format(eg, eH))

  print('--- linear minimal-surface limit: wire eps (x^2 - y^2), V = 0, ramped in 4 steps ---')
  print('{:>8} {:>6} {:>6} {:>12} {:>12} {:>14}'.format('eps', 'conv', 'iters', 'p (mult)', 'max |h - h_lin|', 'err / eps^3'))
  for eps, conv, it, p, err, ratio in check_linear_limit():
    print('{:>8.3f} {:>6} {:>6d} {:>12.2e} {:>12.3e} {:>14.4f}'.format(eps, 'yes' if conv else 'NO', it, p, err, ratio))

  print('--- linearized Laplace-Young: pressure mode, flat wire, centre deflection ---')
  for p in (0.01, 0.1):
    conv, it, h_mid, h_ref = check_linearized_pressure(p)
    print('p = {:<6} conv {:>4} iters {:>3}   h(0.5,0.5) = {:.6e}   series = {:.6e}   rel err = {:.2e}'.format(
      p, 'yes' if conv else 'NO', it, h_mid, h_ref, abs(h_mid - h_ref) / abs(h_ref)))

  print('--- constant level invariance: pressure mode, level 0.3 vs level 0, p = 1 ---')
  err, hc0, hc1 = check_level_invariance(0.3, 1.0)
  print('max |h(level 0.3) - 0.3 - h(level 0)| = {:.2e}   centre h (level 0) = {:.6f}   centre h - level (level 0.3) = {:.6f}'.format(
    err, hc0, hc1))

  print('--- mesh study: cosine wire, volume {}, M = 80, central band 0.2 <= x, y <= 0.8 ---'.format(VOLUME))
  for nc, last in check_mesh(AMP, VOLUME, (8, 10, 12), 80):
    print('n_ctrl = {:>2}  p (multiplier) = {:.6f}   p (Laplace, central mean) = {:.6f}   max dev = {:.2e}   energy = {:.6f}'.format(
      nc, last['p'], last['lap_mean'], last['lap_dev'], last['energy']))

def make_wire(args):
  if args.wire == 'constant':
    return wire_constant(args.level)
  return wire_cosine(args.amp)

def describe(args):
  if args.wire == 'constant':
    wire_txt = 'constant level {}'.format(args.level)
  else:
    wire_txt = 'cosine wire, amplitude {}'.format(args.amp)
  if args.mode == 'volume':
    load_txt = 'target volume {}'.format(args.volume)
  else:
    load_txt = 'prescribed pressure {}'.format(args.pressure)
  return '{}, {}, n_ctrl = {}, M = {}'.format(wire_txt, load_txt, args.n_ctrl, args.m)

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--mode', choices = ('volume', 'pressure'), default = 'volume')
  parser.add_argument('--wire', choices = ('cosine', 'constant'), default = 'cosine')
  parser.add_argument('--level', type = float, default = LEVEL)
  parser.add_argument('--amp', type = float, default = AMP)
  parser.add_argument('--volume', type = float, default = VOLUME)
  parser.add_argument('--pressure', type = float, default = PRESSURE)
  parser.add_argument('--n-ctrl', type = int, default = 10)
  parser.add_argument('--m', type = int, default = 80)
  parser.add_argument('--steps', type = int, default = STEPS)
  parser.add_argument('--check', action = 'store_true')
  parser.add_argument('--outdir', default = '.')
  parser.add_argument('--show', action = 'store_true')
  args = parser.parse_args()

  if args.check:
    run_checks()
    return

  wire = make_wire(args)
  mem = Membrane(args.n_ctrl, args.m, wire)
  print('--- {} ramp: {} ---'.format(args.mode, describe(args)))
  if args.mode == 'volume':
    rows = volume_ramp(mem, args.volume, args.steps)
    ptitle = 'p = {:.4f} (multiplier)'.format(rows[-1]['p'])
  else:
    rows = pressure_ramp(mem, args.pressure, args.steps)
    ptitle = 'p = {:.4f} (prescribed)'.format(rows[-1]['p'])
  print_ramp(rows, args.mode)

  cf = rows[-1]['cf']
  lap = mem.laplace_pressure(cf)
  sg = np.linspace(0.0, 1.0, 41)
  Xe, Ye = np.meshgrid(sg, sg, indexing = 'ij')
  He = mem.evaluate(cf, Xe.ravel(), Ye.ravel()).reshape(Xe.shape)
  bs = np.linspace(0.0, 1.0, 101)
  zero = np.zeros_like(bs)
  one = np.ones_like(bs)

  fig = plt.figure(figsize = (12, 10))
  fig.suptitle('Soap film: {}\n{}, {}'.format(describe(args), ptitle, 'max h = {:.4f}'.format(rows[-1]['hmax'])), fontsize = 10)

  ax = fig.add_subplot(2, 2, 1, projection = '3d')
  ax.plot_surface(Xe, Ye, He, cmap = 'viridis', linewidth = 0, antialiased = True, alpha = 0.9)
  for bx, by in ((zero, bs), (one, bs), (bs, zero), (bs, one)):
    ax.plot(bx, by, wire(bx, by), 'k-', lw = 2)
  ax.set_title('film shape h(x, y) and wire')
  ax.set_xlabel('x')
  ax.set_ylabel('y')
  ax.set_zlabel('h')

  ax = fig.add_subplot(2, 2, 2)
  im = ax.imshow(lap.reshape(args.m, args.m).T, origin = 'lower', extent = (0, 1, 0, 1), cmap = 'RdBu_r')
  fig.colorbar(im, ax = ax, label = '-div(grad h / s)')
  ax.set_title('Laplace pressure field (should be constant)')
  ax.set_xlabel('x')
  ax.set_ylabel('y')

  ax = fig.add_subplot(2, 2, 3)
  ts = [r['t'] for r in rows]
  ax.plot(ts, [r['p'] for r in rows], 'o-', label = 'pressure p')
  ax.plot(ts, [r['lap_mean'] for r in rows], 's--', label = 'Laplace law (central mean)')
  ax.set_xlabel('ramp parameter t')
  ax.set_ylabel('pressure p')
  ax.grid(True)
  ax.legend(loc = 'upper left')
  ax2 = ax.twinx()
  ax2.plot(ts, [r['hc'] for r in rows], 'x:', color = 'tab:green', label = 'centre height h')
  ax2.set_ylabel('centre height h(0.5, 0.5)')
  ax2.legend(loc = 'lower right')

  ax = fig.add_subplot(2, 2, 4)
  ax.semilogy(ts, [max(r['res1'], 1e-16) for r in rows], 'o-', label = '|grad L|' if args.mode == 'volume' else '|grad|')
  if args.mode == 'volume':
    ax.semilogy(ts, [max(r['res2'], 1e-16) for r in rows], 's-', label = '|volume residual|')
  ax.set_xlabel('ramp parameter t')
  ax.set_ylabel('final residual')
  ax.grid(True, which = 'both')
  ax.legend()

  fig.tight_layout()
  os.makedirs(args.outdir, exist_ok = True)
  path = os.path.join(args.outdir, 'demo-ffd-membrane-{}-{}.png'.format(args.mode, args.wire))
  fig.savefig(path, dpi = 120)
  print('saved {}'.format(path))
  if args.show:
    plt.show()
  plt.close(fig)

  print('done.')

if __name__ == '__main__':
  main()
