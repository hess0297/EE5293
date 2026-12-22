WATER PIPE + AIRFOIL CFD GPU PROJECT
====================================

HOW TO RUN
Open CFD_GPU_FineGrid.sln in Visual Studio. Use Release | x64 and Ctrl+F5.
Needs a working OpenCL driver (AMD, NVIDIA or Intel) and OpenCL.lib.
The program must run from the project folder so it can find kernels/.

FILES
main.cpp         Settings you can change, and the loop over every case.
simulation.h/.cpp  Runs one simulation: the time step loop and the checks.
cfdData.h        Constants and the Settings, RunInfo and Result structs.
Flow.h/.cpp      The Flow class: the grid of cell types, u, v and p.
geometry.h/.cpp  Reads geometry_*.txt and builds the starting flow (OpenMP).
Gpu.h            The Gpu class: owns the GPU, the kernels and GPU arrays.
gpuSetup.cpp     Gpu functions: find the GPU, compile kernels, copy data,
                 set kernel arguments.
gpuMath.cpp      Gpu functions the optimizer calls: loss, gradient,
                 search direction, trial flow, sums, coordinate sweep.
gpuPressure.cpp  Gpu functions that make the starting guess of a time step.
optimizer.h/.cpp Coordinate descent, gradient descent, conjugate gradient.
output.h/.cpp    Saves the CSV files.
kernels/*.cl     The eight OpenCL kernel files (run on the GPU).
plot_results.py  Makes plots from the CSV files.

HOW IT WORKS
Each time step is an optimization problem: change u, v and p until the
Navier-Stokes residuals (the "loss") are as small as possible.
The flow stays on the GPU the whole time. The CPU only receives single
numbers (a loss or a dot product) and decides which step to take.

Each time step has two parts:
1. Starting guess (gpuPressure.cpp, kernels/pressure.cl). Predict the
   velocity, then find the pressure that makes the flow into every cell equal
   to the flow out. This is a quadratic problem, solved with the linear
   conjugate gradient method. It is the same for all three optimizers.
2. Main problem (optimizer.cpp). Lower the nonlinear Navier-Stokes loss with
   coordinate descent, gradient descent or nonlinear conjugate gradient.
initial_rms in history_*.csv is the RMS after part 1, and final_rms is the
RMS after part 2.

CASES
Two geometries:
1. water_pipe: 2D channel of water with a vertical branch.
2. airfoil: NACA 0012-like airfoil in air. Top and bottom are far-field
   boundaries (cell type 4), not walls.
Each geometry has two inputs with the same start and end speed:
    step   the inlet speed changes almost at once
    ramp   the inlet speed changes with a constant acceleration

                 speed (m/s)    step time   ramp time   total time
    water_pipe   0.05 to 0.10   0.01 s      0.2 s       0.5 s
    airfoil      20 to 25       0.0002 s    0.01 s      0.02 s

The step takes a few time steps, because an instant jump causes a false
pressure spike. The airfoil ramp is 500 m/s^2. That is much more than a real
aircraft, but it lets the air react during a short simulation.

SETTINGS (constants at the top of main.cpp)
    GRID_SCALE = 1;                1, 2 or 4 (uses geometry_*_x2/_x4.txt)
    COORDINATE_ITERATIONS = 1000;  the most iterations in each time step
    GRADIENT_ITERATIONS = 1000;    for each optimization method
    CONJUGATE_ITERATIONS = 1000;
    LEARNING_RATE = 0.1;
    TOLERANCE = 1e-5;
    COMPARE_LEARNING_RATES = false; true uses 0.1, 1.0 and 0.01
    WATER_... and AIRFOIL_...      speeds, times and number of time steps
This runs 2 geometries x 2 inputs x 3 optimizers = 12 simulations.
If COMPARE_LEARNING_RATES is true: 36 simulations.
A finer grid gets more time steps automatically. If the Courant number (CFL)
is above 0.5, the program stops before the first simulation. Increase
WATER_INTERVALS or AIRFOIL_INTERVALS.
The three iteration limits are the same, so the comparison is fair. An
optimizer stops sooner for one of these reasons:
    tolerance   the RMS reached TOLERANCE
    stalled     the loss stopped changing (EPSILON in optimizer.cpp)
    no_step     no step size lowered the loss
    limit       it ran out of iterations
If the check of the last RMS prints FAIL, look at the stop reasons.

OUTPUT (results folder)
summary.csv         one row per finished simulation, with the number of time
                    steps for each stop reason
speed_*.csv         each step's inlet speed, RMS, iterations, run time,
                    inlet flow, outlet flow and pressure
convergence_*.csv   RMS and optimizer time after each iteration
history_*.csv       one row per time step, with the stop reason
flow_*.csv          final velocity and pressure of every cell
File names are geometry_input_method_lr_rate, for example
flow_water_pipe_ramp_gradient_descent_lr_0.100000.csv
Files from older versions have no step or ramp in the name. Move them out of
the results folder, or they will show up in the new plots.
Before a long run on Windows: python overnight_settings.py on
It turns off sleep and closes OneDrive. After the run, use off to undo it.
To compare the optimizers: python compare_optimizers.py
It makes comparison.csv, and the compare_iterations_*.png and
compare_time_*.png plots. The optimizer time leaves out the starting guess and
saving files.
To plot: python plot_results.py
The pressure_*.png plots show how each case reacts to the step or ramp. The
pressure is the average next to the pipe inlet, or the highest pressure on the
front of the airfoil. The outlets have zero pressure.
The response_*.png plots compare the inlet and outlet flow. The two lines are
on top of each other, because the fluid can not be compressed.
The speed and convergence files are saved every time step, so progress
is kept if a long run is stopped. They can not be used to restart a run.

PHYSICAL LIMITATIONS - PLEASE READ
- Incompressible 2D Navier-Stokes residual minimization, no turbulence model.
- This is a teaching example, not a validated aircraft analysis.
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
  with sigma = ARMIJO_SIGMA = 1e-4 (optimizer.cpp and coordinates.cl).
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

CHANGES AFTER VERSION 6 (course style, step and ramp)
- All C++ and .cl files follow cpp-instructions-for-ai.md. This replaces the
  version 5 rule about NULL: pointers now use nullptr.
- vector was replaced with arrays. The Flow struct is now a class that owns
  its arrays. Long functions were split into short ones.
- The equations did not change.
- Every geometry runs a step and a ramp. These replace WATER_STEP_TEST.
- Each optimization method has its own iteration limit.
- summary.csv has an input column. speed_*.csv has inlet_flow and
  outlet_flow columns.

MISSING WATER FIX
Before, about 80% of the new inlet flow never reached the outlets.
- The loss now adds the flow through the four sides of each cell
  (findSideSpeed in kernels/physics.cl). Two cells share the same speed for
  the side between them, so water that disappears always raises the loss.
  Before, the Rhie-Chow term next to the inlet could hide it.
- Every time step starts from a flow that conserves mass. The optimizers
  alone need far too many iterations to push the new flow through the pipe.
- RMS values can not be compared with older results.

OPTIMIZER COMPARISON
- All three methods have the same iteration limit and the same stall check.
  Before, only coordinate descent stopped when it stalled.
- The program saves why each time step stopped and the time of every
  iteration.
- compare_optimizers.py is new.

LECTURE VERSION OF THE OPTIMIZERS
The optimizers only use methods from the EE 5239 lectures:
- Gradient descent: gradient methods part a, pages 15 to 18.
- Armijo rule, cutting the step in half: part a, page 23.
- Coordinate descent with a gradient step: Lecture 4, pages 7 to 10. Every
  sweep uses the same order. The GPU changes a group of cells together, which
  gives the same answer as one at a time (kernels/coordinates.cl).
- Conjugate gradient: beta from Lecture 3, page 48, and the exact step from
  Lecture 3, page 43. These need a quadratic loss, so the loss is treated as
  a quadratic near the current flow (part a, page 21). The Armijo rule then
  checks the step with the real loss.
- Stopping: Lecture 5, page 39. The change is divided by the loss, because
  the loss is a very small number.
Removed: the Polak-Ribiere+ rules, restarts, limits on the parabola step, and
stopping after five weak iterations in a row.
The lectures need the gradient but do not say how to calculate it. The code
measures each slope with a small change up and down (kernels/gradients.cl).
Results from before this change can not be mixed with new ones.
