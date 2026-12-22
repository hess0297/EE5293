#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdlib>
#include <omp.h>
#include "cfdData.h"
#include "geometry.h"
#include "output.h"
#include "Gpu.h"
#include "optimizer.h"
using namespace std;

// ------------------------------------------------------------------
//  Settings you can change
// ------------------------------------------------------------------
const int GRID_SCALE = 1;            // 1, 2 or 4 (picks the geometry file)
const int MAX_ITERATIONS = 50;       // optimizer iterations per time step
const double LEARNING_RATE = 0.1;
const double TOLERANCE = 1e-4;       // stop when RMS residual is this small
// (1e-3 is too loose: the flow freezes)

// true = run every case with learning rates 0.01, 0.1 and 1.0
const bool COMPARE_LEARNING_RATES = false;

// Water pipe: normal run
const double WATER_DURATION = 0.05;
const int WATER_STEPS = 1001;
const double WATER_JUMP_TIME = 0.02;
const double WATER_RAMP_TIME = 3.0;   // time to speed up after the jump, s

// Water pipe: step test. true = the inlet jumps from 0.05 to 0.25 m/s
// at WATER_JUMP_TIME and the run lasts long enough for the flow to
// settle. false = the normal run above. Only the water uses these.
const bool WATER_STEP_TEST = true;
// dt = duration / (steps - 1). Keep the CFL at or below 0.5:
// dt <= 0.001 s at GRID_SCALE 1, 0.0005 s at 2, 0.00025 s at 4.
const double STEP_TEST_DURATION = 1.5;     // s (about 4 trips through the pipe)
const int STEP_TEST_STEPS = 1667;           // dt = 0.0009 s, CFL 0.45
const double STEP_TEST_RAMP_TIME = 0.001;  // almost a sharp step, s
const double STEP_TEST_TOLERANCE = 1e-4;   // reachable, and well below the
// 5e-4 that the jump causes

// Airfoil: dt = 0.002 / 200 = 0.00001 s (CFL 0.5, the largest allowed)
const double AIRFOIL_DURATION = 0.03;
const int AIRFOIL_STEPS = 751;

// Speed of the air at the start. Use 0.0 for the real run. For a short
// test use 20.0: starting from 0 m/s the air is so slow that the RMS is
// already below the tolerance, so the optimizers never run.
const double AIRFOIL_START_SPEED = 20.0;

const double MAX_CFL = 0.5;          // largest allowed Courant number

// Function prototypes
string methodName(int method);
double boundarySpeed(const Settings& settings, double time);
Settings makeSettings(bool airfoil, double learningRate);
bool runSimulation(Gpu& gpu, const Settings& settings,
    const string& geometry, int method, bool firstSummary);
bool checkRun(const vector<Result>& history, const Settings& settings);
void checkResultsFolder();

int main() {
    Gpu gpu;
    Settings settings;
    string geometries[2] = { "water_pipe", "airfoil" };
    double rates[3] = { 0.01, 0.1, 1.0 };
    double learningRate;
    double cfl;
    int rateCount = 1;
    int totalRuns = 0;
    int passedRuns = 0;
    bool firstSummary = true;
    bool airfoil;

    cout << "OpenMP max CPU threads: " << omp_get_max_threads() << endl;

    gpu.start();
    checkResultsFolder();

    if (COMPARE_LEARNING_RATES) {
        rateCount = 3;
    }

    // Every learning rate, every geometry, every optimizer.
    for (int r = 0; r < rateCount; r++) {
        for (int g = 0; g < 2; g++) {
            learningRate = LEARNING_RATE;
            if (COMPARE_LEARNING_RATES) {
                learningRate = rates[r];
            }

            airfoil = (g == 1);
            settings = makeSettings(airfoil, learningRate);

            // The Courant number: how many cells the flow moves in one
            // time step. Above 0.5 the time steps are too big.
            cfl = settings.inletSpeed * settings.dt / settings.dx;

            cout << "\nGeometry: " << geometries[g] << endl;
            cout << "Time steps: " << settings.timeSteps << endl;
            cout << "Time step size: " << settings.dt << " s" << endl;
            cout << "Maximum inlet CFL: " << cfl << endl;

            if (cfl > MAX_CFL) {
                stopWithError("Time step too large. "
                    "Increase the number of steps.");
            }

            for (int method = 0; method < 3; method++) {
                totalRuns++;
                if (runSimulation(gpu, settings, geometries[g], method,
                    firstSummary)) {
                    passedRuns++;
                }
                firstSummary = false;
            }
        }
    }

    cout << "\nFinished. Results are in the results folder." << endl;
    cout << "Optimizer checks passed: " << passedRuns << " of " << totalRuns
        << " simulations" << endl;
    return 0;
}

/*
    stopWithError: prints an error message and ends the program.
    Precondition:  message describes what went wrong
    Postcondition: the program ends with exit code 1
*/
void stopWithError(const string& message) {
    cerr << "ERROR: " << message << endl;
    exit(1);
}

/*
    checkResultsFolder: makes sure the results folder exists, by trying
    to create a small file in it.
    Precondition:  none
    Postcondition: the program stops with a message if there is no
                   results folder next to the program files
*/
void checkResultsFolder() {
    ofstream testFile;

    testFile.open("results/test.txt");
    if (!testFile) {
        stopWithError("There is no results folder. Make a folder called "
            "results in the project folder and run again.");
    }
    testFile << "The program can write to this folder.\n";
    testFile.close();
}

/*
    methodName: the name of an optimization method, used in file names.
    Precondition:  method is 0, 1 or 2
    Postcondition: returns the name
*/
string methodName(int method) {
    string name;

    if (method == COORDINATE_DESCENT) {
        name = "coordinate_descent";
    }
    else if (method == GRADIENT_DESCENT) {
        name = "gradient_descent";
    }
    else {
        name = "nonlinear_conjugate_gradient";
    }

    return name;
}

/*
    boundarySpeed: the inlet speed at a simulated time.
    Water: stays at initialSpeed until WATER_JUMP_TIME, then rises in a
           straight line to inletSpeed (over WATER_RAMP_TIME, or
           STEP_TEST_RAMP_TIME in the step test).
    Air:   speeds up at 5 m/s^2 until it reaches inletSpeed.
    Precondition:  time is in seconds
    Postcondition: returns the speed in m/s
*/
double boundarySpeed(const Settings& settings, double time) {
    double rampDuration;             // water speed-up time, s
    double acceleration = 5.0;       // air acceleration, m/s^2
    double fraction;
    double speed;

    if (WATER_STEP_TEST) {
        rampDuration = STEP_TEST_RAMP_TIME;
    }
    else {
        rampDuration = WATER_RAMP_TIME;
    }

    if (settings.externalFlow) {
        speed = settings.initialSpeed + acceleration * time;
        if (speed > settings.inletSpeed) {
            speed = settings.inletSpeed;
        }
    }
    else if (time < WATER_JUMP_TIME) {
        speed = settings.initialSpeed;
    }
    else if (time >= WATER_JUMP_TIME + rampDuration) {
        speed = settings.inletSpeed;
    }
    else {
        fraction = (time - WATER_JUMP_TIME) / rampDuration;
        speed = settings.initialSpeed
            + fraction * (settings.inletSpeed - settings.initialSpeed);
    }

    return speed;
}

/*
    makeSettings: fills in the Settings for the water pipe or the airfoil.
    Precondition:  airfoil is true for the airfoil, false for the pipe
    Postcondition: returns the settings; stops the program if they are
                   not valid
*/
Settings makeSettings(bool airfoil, double learningRate) {
    Settings settings;

    settings.maxIterations = MAX_ITERATIONS;
    settings.maxLineSearch = 12;         // a step can be halved 12 times
    settings.continuityWeight = 2.0;     // weight on continuity residual
    settings.tolerance = TOLERANCE;
    settings.learningRate = learningRate;
    settings.externalFlow = airfoil;

    if (airfoil) {
        // Air at room temperature.
        settings.density = 1.225;
        settings.viscosity = 1.5e-5;
        settings.initialSpeed = AIRFOIL_START_SPEED;
        settings.inletSpeed = 100.0;
        settings.dx = 0.002 / GRID_SCALE;
        settings.timeSteps = AIRFOIL_STEPS;
        settings.dt = AIRFOIL_DURATION / (AIRFOIL_STEPS - 1);
    }
    else {
        // Water.
        settings.density = 998.0;
        settings.viscosity = 1.0e-6;
        settings.initialSpeed = 0.05;
        settings.inletSpeed = 0.25;
        settings.dx = 0.0005 / GRID_SCALE;
        if (WATER_STEP_TEST) {
            settings.timeSteps = STEP_TEST_STEPS;
            settings.dt = STEP_TEST_DURATION / (STEP_TEST_STEPS - 1);
            settings.tolerance = STEP_TEST_TOLERANCE;
        }
        else {
            settings.timeSteps = WATER_STEPS;
            settings.dt = WATER_DURATION / (WATER_STEPS - 1);
        }
    }

    if (settings.timeSteps < 2 || MAX_ITERATIONS < 1 || GRID_SCALE < 1
        || settings.dt <= 0 || settings.dx <= 0) {
        stopWithError("Invalid simulation settings");
    }

    return settings;
}

/*
    runSimulation: runs one geometry with one optimizer and saves it.
    Precondition:  gpu.start() was called; the results folder exists
    Postcondition: the convergence, speed, history and flow CSV files
                   are written and one row is added to summary.csv;
                   returns true if the optimizer passed every check
*/
bool runSimulation(Gpu& gpu, const Settings& settings,
    const string& geometry, int method, bool firstSummary) {
    string geometryFile;
    string name;
    Flow flow;
    vector<Result> history;
    vector<double> residuals;
    Result result;
    ofstream convergenceFile;
    ofstream speedFile;
    double startTime;
    double seconds;
    double time;
    double speed;
    int iterationCount;

    // Pick the geometry file, for example geometry_airfoil_x2.txt
    geometryFile = "geometry_" + geometry;
    if (GRID_SCALE > 1) {
        geometryFile += "_x" + to_string(GRID_SCALE);
    }
    geometryFile += ".txt";

    // Make the starting flow on the CPU, then copy it to the GPU.
    flow = loadGeometry(geometryFile);
    initializeFlow(flow, settings);
    gpu.loadFlow(flow, settings);

    // Name used in every output file of this run.
    name = geometry + "_" + methodName(method) + "_lr_"
        + to_string(settings.learningRate);
    cout << "\n" << name << " (" << flow.nx << "x" << flow.ny << ")"
        << endl;

    // These two files are written during the run, so progress is
    // saved even if a long run is stopped early.
    convergenceFile.open("results/convergence_" + name + ".csv");
    speedFile.open("results/speed_" + name + ".csv");
    if (!convergenceFile || !speedFile) {
        stopWithError("Cannot create CSV files");
    }
    convergenceFile << "step,iteration,rms\n";
    speedFile << "step,time_s,speed_m_s,iterations,rms,seconds\n";

    startTime = omp_get_wtime();         // wall clock time in seconds

    for (int step = 1; step <= settings.timeSteps; step++) {
        time = (step - 1) * settings.dt;
        speed = boundarySpeed(settings, time);

        // Save the old flow, set the new inlet speed, then solve.
        gpu.beginTimeStep();
        gpu.setBoundarySpeed(speed);
        result = optimize(gpu, settings, method, residuals);
        gpu.finishTimeStep();

        history.push_back(result);
        seconds = omp_get_wtime() - startTime;

        speedFile << step << "," << time << "," << speed << ","
            << result.iterations << "," << result.finalRMS << ","
            << seconds << "\n";
        speedFile.flush();

        iterationCount = residuals.size();
        for (int k = 0; k < iterationCount; k++) {
            convergenceFile << step << "," << k << "," << residuals[k]
                << "\n";
        }
        convergenceFile.flush();

        // Show progress on the first step, every 100 steps, and the last.
        if (step == 1 || step % 100 == 0 || step == settings.timeSteps) {
            cout << "  step " << step << "/" << settings.timeSteps
                << ", time " << time << " s, speed " << speed
                << " m/s, iterations " << result.iterations
                << ", RMS " << result.finalRMS << endl;
        }
    }

    convergenceFile.close();
    speedFile.close();

    // Copy the finished flow back to the CPU and save everything.
    gpu.downloadFlow(flow);
    seconds = omp_get_wtime() - startTime;

    saveFlow("results/flow_" + name + ".csv", flow, settings);
    saveHistory("results/history_" + name + ".csv", history, settings.dt);
    addSummary("results/summary.csv", firstSummary, geometry,
        methodName(method), settings.learningRate, history, flow,
        settings, seconds);

    cout << "  Saved files (" << seconds << " seconds)" << endl;

    return checkRun(history, settings);
}

/*
    checkRun: checks that the optimizer did its job in one simulation.
      Check 1: it ran at least one iteration (or nothing was tested)
      Check 2: no time step ended with a bigger RMS than it started with
      Check 3: the last time step reached the tolerance
    Precondition:  history has one Result for every time step
    Postcondition: prints PASS or FAIL for each check; returns true if
                   all three passed
*/
bool checkRun(const vector<Result>& history, const Settings& settings) {
    int steps = history.size();
    int totalIterations = 0;
    int worseSteps = 0;
    double lastRMS;
    bool passed = true;

    for (int k = 0; k < steps; k++) {
        totalIterations += history[k].iterations;
        if (history[k].finalRMS > history[k].initialRMS) {
            worseSteps++;
        }
    }
    lastRMS = history[steps - 1].finalRMS;

    // Check 1: the optimizer actually ran.
    if (totalIterations > 0) {
        cout << "  PASS  optimizer ran " << totalIterations
            << " iterations" << endl;
    }
    else {
        cout << "  FAIL  optimizer never ran (RMS was already below "
            << "the tolerance)" << endl;
        passed = false;
    }

    // Check 2: the optimizer never made a time step worse.
    if (worseSteps == 0) {
        cout << "  PASS  no time step got worse" << endl;
    }
    else {
        cout << "  FAIL  " << worseSteps << " time steps ended with a "
            << "bigger RMS than they started with" << endl;
        passed = false;
    }

    // Check 3: the last time step reached the tolerance.
    if (lastRMS <= settings.tolerance) {
        cout << "  PASS  last step RMS " << lastRMS << " <= tolerance "
            << settings.tolerance << endl;
    }
    else {
        cout << "  FAIL  last step RMS " << lastRMS << " > tolerance "
            << settings.tolerance << endl;
        passed = false;
    }

    return passed;
}