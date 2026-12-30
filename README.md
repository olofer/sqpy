# sqpy
Plain-python sequential quadratic programming. Requires `numpy`, `scipy.sparse`, `scipy.linalg`, and `scipy.sparse.linalg`. Some examples and test programs require `cvxopt` as reference solver. Some examples require `sympy` for automatic generation of Jacobian and Hessian functions. Demos that plot results require `matplotlib`. Includes a non-trivial demo application (`sym-lv.ipynb`) using trapezoidal transcription of nonlinear dynamical system equations.

Sparse Gauss-Newton demo: `python3 demo-gaussnewton.py [--n 150] [--no-timing] [--outdir .] [--show]` solves a steady nonlinear plate with a thermostat on a large sparse grid and plots the results. See the script header for the method and when it is suitable.

Newton-PTC demo: `python3 demo-newton-ptc.py [--method burgers] [--n 40] [--nu 0.01] [--no-sweep] [--outdir .] [--show]` solves a steady viscous Burgers equilibrium by pseudo-time continuation and compares it with pure Newton and a line search. `--method diode` solves a current-driven Shockley diode stack (`--n 8 --current 1e-3 --is 1e-12 --vt 0.026`). See the script header for when PTC is the method that finds the stable root.

