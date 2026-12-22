WATER PIPE + AIRFOIL CFD GPU PROJECT
====================================

HOW TO RUN
Open CFD_GPU_FineGrid.sln in Visual Studio. Use Release | x64 and Ctrl+F5.
Needs a working OpenCL driver (AMD, NVIDIA or Intel) and OpenCL.lib.
The program must run from the project folder so it can find kernels/.

FILES
main.cpp         Settings you can change, and the time step loop.
cfdData.h        Cell type constants and the Settings, Flow, Result structs.
geometry.h/.cpp  Reads geometry_*.txt and builds the starting flow (OpenMP).
Gpu.h            The Gpu class: owns the GPU, the kernels and GPU arrays.
gpuSetup.cpp     Gpu functions: find the GPU, compile kernels, copy data,
                 set kernel arguments.
gpuMath.cpp      Gpu functions the optimizer calls: loss, gradient,
                 search direction, trial flow, sums, coordinate sweep.
optimizer.h/.cpp Coordinate descent, gradient descent, conjugate gradient.
output.h/.cpp    Saves the CSV files.
kernels/*.cl     The seven OpenCL kernel files (run on the GPU).
plot_results.py  Makes plots from the CSV files.

HOW IT WORKS
Each time step is an optimization problem: change u, v and p until the
Navier-Stokes residuals (the "loss") are as small as possible.
The flow stays on the GPU the whole time. The CPU only receives single
numbers (a loss or a dot product) and decides which step to take.

TWO CASES
1. water_pipe: 2D channel of water. The inlet stays at 0.05 m/s until
   WATER_JUMP_TIME, then rises to 0.25 m/s over 3 seconds.
2. airfoil: NACA 0012-like airfoil in air. The air speeds up at 5 m/s^2
   from 0 toward 100 m/s. Top and bottom are far-field boundaries
   (cell type 4), not walls.

SETTINGS (constants at the top of main.cpp)
    GRID_SCALE = 1;                1, 2 or 4 (uses geometry_*_x2/_x4.txt)
    MAX_ITERATIONS = 100;          optimizer iterations per time step
    LEARNING_RATE = 0.1;
    TOLERANCE = 0.001;
    COMPARE_LEARNING_RATES = false;
    WATER_DURATION = 5.0;   WATER_STEPS = 25001;   WATER_JUMP_TIME = 1.0;
    AIRFOIL_DURATION = 0.01;   AIRFOIL_STEPS = 1001;
This runs 2 geometries x 3 optimizers = 6 simulations.
If COMPARE_LEARNING_RATES is true: 18 simulations.
If the Courant number (CFL) is above 0.5 the program stops; add more steps.

OUTPUT (results folder)
summary.csv         one row per finished simulation
speed_*.csv         each step's inlet speed, RMS, iterations and run time
convergence_*.csv   RMS after each optimizer iteration
history_*.csv       one row per time step
flow_*.csv          final velocity and pressure of every cell
To plot: python plot_results.py
The speed and convergence files are saved every time step, so progress
is kept if a long run is stopped. They can not be used to restart a run.

PHYSICAL LIMITATIONS - PLEASE READ
- Incompressible 2D Navier-Stokes residual minimization, no turbulence model.
- Air at 100 m/s is near Mach 0.3, where incompressible modeling becomes
  borderline. This is a teaching example, not a validated aircraft analysis.
- Airfoil Reynolds number may be high enough for turbulence; this solver does
  not model it. No accurate lift/drag claims should be made.
- Water pipe is a 2D planar channel, NOT an axisymmetric circular pipe.
- The airfoil is in a rectangular far-field box. Larger outer domains and
  more realistic far-field/outflow conditions would improve validity.
- A small residual alone does not verify mass conservation or correctness.
- Inlet/outlet flux in summary.csv is not a complete mass conservation
  measure for the airfoil: top and bottom are open far-fields.
- Always review the residual trends and velocity/pressure plots.

CHANGES IN THIS VERSION
- Outlets work on any edge (right, top or bottom). kernels/boundaries.cl
  and kernels/physics.cl copy the outlet velocity from the fluid cell
  next to the outlet (before, always from the cell to the left).
- The water inlet profile uses the inlet opening, not the grid height.
- The first line of a geometry file is the TOP of the picture (y up).
- geometry_water_pipe*.txt: the vertical branch has the same diameter as
  the main pipe (made by generate_geometry.py).
- summary.csv has outlet_flux_right and outlet_flux_top columns.
- Nonlinear conjugate gradient: Polak-Ribiere+ beta and a parabola-fit
  line search (optimizer.cpp).
- Upwind convection (UPWIND in kernels/physics.cl, 1 = on). Central
  differences let a cell-to-cell checkerboard grow, which made conjugate
  gradient blow up on the airfoil. Upwinding adds numerical viscosity.
- If no GPU is found, any OpenCL device (such as a CPU driver) is used.
- visualize_flows.py: python visualize_flows.py [--show]
  Speed/streamlines, pressure, outlet velocity profiles and in/out flow
  rates for every flow_*.csv, plus all_final_flows.png and RMS history.
  Prints an OUTLET CHECK (PASS/FAIL) table.

CHANGES IN VERSION 3
- Rhie-Chow pressure correction in the continuity residual (RHIE_CHOW in
  kernels/physics.cl). Removes the striped (checkerboard) pressure and
  the zig-zag outlet velocity. A pressure now affects cells up to 2 away,
  so gradients.cl and coordinates.cl check 9 cells for pressure, and
  coordinate descent uses 25 colors (5 x 5) instead of 9.
- Water starts as fully developed flow: the inlet parabola in every
  column of the main pipe, still water in the branch (geometry.cpp).
- The outlets are still "zero gradient" (they copy the fluid next to
  them). They are NOT forced to be parabolic: with two outlets that would
  force how the flow splits. A developed flow arrives parabolic anyway.

CHANGES IN VERSION 4
- Armijo rule in every line search (EE5239 gradient methods part a):
  a step alpha along d is accepted only if
      f(x + alpha d) - f(x) <= sigma * alpha * <grad f(x), d>
  with sigma = ARMIJO_SIGMA = 1e-4 (optimizer.cpp and kernels/physics.cl).
  Gradient descent: s = learning rate, beta = 0.5.
  Conjugate gradient: the parabola step and the trial step must pass it.
  Coordinate descent: checked per coordinate in kernels/coordinates.cl.

CHANGES IN VERSION 5 (simpler code)
- Beginner syntax everywhere: no nullptr (NULL instead), no "= delete",
  no default member values (constructors and functions set them), no
  ternary "? :" (if/else instead), no <filesystem>.
- Gpu has a constructor Gpu::Gpu() that sets every handle to NULL.
- The GPU search is one function, findDevice(), used twice (GPU first,
  then any device).
- The "results" folder must exist next to the program. It is in the zip.
  If it is missing, the program stops and tells you to make it.
- optimizer.cpp rewritten with short functions: armijo(), lineSearch()
  (gradient descent) and parabolaLineSearch() (conjugate gradient).
- Python files use only loops, if/else and plain functions (no pathlib,
  argparse, lambdas or list comprehensions). Set SHOW_PICTURES = True in
  visualize_flows.py to open the pictures in windows.

CHANGES IN VERSION 6 (water step test)
- main.cpp has WATER_STEP_TEST. true = the inlet jumps from 0.05 to
  0.25 m/s at 0.02 s (in 0.001 s), the run lasts 1 s (2001 steps) and the
  water uses tolerance 1e-5. false = the normal 0.05 s run.
- WATER_RAMP_TIME (3 s) is now a setting at the top of main.cpp.
- With GRID_SCALE = 4 the step test stops at the CFL check. Use
  STEP_TEST_STEPS = 4001 there.
