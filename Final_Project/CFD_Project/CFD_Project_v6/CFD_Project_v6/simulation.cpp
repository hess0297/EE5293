//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - simulation.cpp
//
// Purpose: Runs one simulation from the first time step to the last, saves
//          the results and checks them.
//****************************************************************************
#include <iostream>
#include <fstream>
#include <string>
#include <omp.h>
#include "simulation.h"
#include "Flow.h"
#include "geometry.h"
#include "optimizer.h"
#include "output.h"
using namespace std;

const string RESULTS_FOLDER = "results/";
const int PRINT_EVERY = 50;         // time steps between progress messages

// Function prototypes (only used in this file)
double findInletSpeed(const Settings &settings, double time);
void solveTimeSteps(Gpu &gpu, const Settings &settings, const RunInfo &run,
                    int method, Flow &flow, Result history[]);
void openTimeFiles(const RunInfo &run, ofstream &speedFile,
                   ofstream &convergenceFile);
void saveTimeStep(ofstream &speedFile, int step, double time, double speed,
                  const Result &result, double seconds, const Flow &flow,
                  const Settings &settings);
void saveResiduals(ofstream &convergenceFile, int step,
                   const double residuals[], const double seconds[],
                   int count);
bool checkRun(const Result history[], const Settings &settings);
void printCheck(bool isPassed);

//****************************************************************************
// Purpose: Run one simulation.
//
// Parameters: gpu      - the graphics card
//             settings - the simulation
//             run      - the names used in the output files
//             method   - the optimization method
//             isFirst  - true for the first simulation of the program
//
// Pre:  gpu.start() was called, and the results folder exists.
//
// Post: The CSV files are saved. Returns true if every check passed.
//****************************************************************************
bool runSimulation(Gpu &gpu, const Settings &settings, const RunInfo &run,
                   int method, bool isFirst){
    Flow flow;
    Result *history = new Result[settings.timeSteps];
    double startTime = 0.0;
    double seconds = 0.0;
    bool isPassed = false;

    loadGeometry(settings.geometryFile, flow);
    initializeFlow(flow, settings);
    gpu.loadFlow(flow, settings);
    cout << "\n" << run.fileName << " (" << flow.getNx() << " x "
         << flow.getNy() << " cells)" << endl;

    startTime = omp_get_wtime();
    solveTimeSteps(gpu, settings, run, method, flow, history);
    seconds = omp_get_wtime() - startTime;

    saveFlow(RESULTS_FOLDER + "flow_" + run.fileName + ".csv", flow,
             settings.dx);
    saveHistory(RESULTS_FOLDER + "history_" + run.fileName + ".csv", history,
                settings.timeSteps, settings.dt);
    addSummary(RESULTS_FOLDER + "summary.csv", isFirst, run, settings, flow,
               history, seconds);
    cout << "  Saved files (" << seconds << " seconds)" << endl;

    isPassed = checkRun(history, settings);
    delete [] history;

    return isPassed;
}// end runSimulation

//****************************************************************************
// Purpose: Find the inlet speed at one time. A step and a ramp use the same
//          formula. A step only has a much shorter changeTime.
//
// Parameters: settings - the simulation
//             time     - simulated time, s
//
// Pre:  settings.changeTime > 0
//
// Post: Returns the speed, m/s.
//****************************************************************************
double findInletSpeed(const Settings &settings, double time){
    double fraction = (time - settings.changeStart) / settings.changeTime;

    if(fraction < 0.0){
        fraction = 0.0;             // the change has not started
    }
    else if(fraction > 1.0){
        fraction = 1.0;             // the change is finished
    }

    return settings.startSpeed
           + fraction * (settings.endSpeed - settings.startSpeed);
}// end findInletSpeed

//****************************************************************************
// Purpose: Solve every time step.
//
// Parameters: gpu      - holds the starting flow
//             settings - the simulation
//             run      - the names used in the output files
//             method   - the optimization method
//             flow     - set to the final flow
//             history  - filled with one Result for each time step
//
// Pre:  history has room for settings.timeSteps values.
//
// Post: The speed and convergence files are saved. They are written during
//       the run, so progress is kept if the program is stopped early.
//****************************************************************************
void solveTimeSteps(Gpu &gpu, const Settings &settings, const RunInfo &run,
                    int method, Flow &flow, Result history[]){
    ofstream speedFile;
    ofstream convergenceFile;
    double *residuals = new double[settings.maxIterations + 1];
    double *seconds = new double[settings.maxIterations + 1];
    double startTime = omp_get_wtime();
    double time = 0.0;
    double speed = 0.0;

    openTimeFiles(run, speedFile, convergenceFile);

    for(int k = 0; k < settings.timeSteps; k++){
        time = k * settings.dt;
        speed = findInletSpeed(settings, time);

        // Save the old flow, set the new inlet speed, make a starting guess
        // that conserves mass, then solve.
        gpu.beginTimeStep();
        gpu.setBoundarySpeed(speed);
        gpu.makeStartingGuess(settings.tolerance);
        history[k] = optimize(gpu, settings, method, residuals, seconds);
        gpu.finishTimeStep();
        gpu.downloadFlow(flow);

        saveTimeStep(speedFile, k + 1, time, speed, history[k],
                     omp_get_wtime() - startTime, flow, settings);
        saveResiduals(convergenceFile, k + 1, residuals, seconds,
                      history[k].iterations + 1);

        if(k % PRINT_EVERY == 0 || k == settings.timeSteps - 1){
            cout << "  step " << k + 1 << "/" << settings.timeSteps
                 << ", time " << time << " s, speed " << speed
                 << " m/s, iterations " << history[k].iterations
                 << ", RMS " << history[k].finalRms << endl;
        }
    }

    speedFile.close();
    convergenceFile.close();
    delete [] residuals;
    delete [] seconds;
}// end solveTimeSteps

//****************************************************************************
// Purpose: Open the two files that are written during a run.
//
// Parameters: run             - the names used in the output files
//             speedFile       - the file with one row for each time step
//             convergenceFile - the file with one row for each iteration
//
// Pre:  The files are not open.
//
// Post: Both files are open and have a header row. Ends the program if a
//       file can not be opened.
//****************************************************************************
void openTimeFiles(const RunInfo &run, ofstream &speedFile,
                   ofstream &convergenceFile){
    string speedName = RESULTS_FOLDER + "speed_" + run.fileName + ".csv";
    string convergenceName = RESULTS_FOLDER + "convergence_" + run.fileName
                             + ".csv";

    speedFile.open(speedName);
    if(!speedFile){
        stopWithError("Cannot save " + speedName);
    }
    speedFile << "step,time_s,speed_m_s,iterations,rms,seconds,"
              << "inlet_flow,outlet_flow,pressure_pa\n";

    convergenceFile.open(convergenceName);
    if(!convergenceFile){
        stopWithError("Cannot save " + convergenceName);
    }
    convergenceFile << "step,iteration,rms,seconds\n";
}// end openTimeFiles

//****************************************************************************
// Purpose: Save one time step. The pressure shows how the fluid reacts to
//          the step or the ramp. It is measured next to the inlet of the
//          water pipe, or on the front of the airfoil.
//
// Parameters: speedFile - the file to write
//             step      - the time step number, starting at 1
//             time      - simulated time, s
//             speed     - inlet speed, m/s
//             result    - what the optimizer did
//             seconds   - how long the run has taken so far
//             flow      - the flow at the end of the time step
//             settings  - the simulation
//
// Pre:  speedFile is open.
//
// Post: One row is added to the file.
//****************************************************************************
void saveTimeStep(ofstream &speedFile, int step, double time, double speed,
                  const Result &result, double seconds, const Flow &flow,
                  const Settings &settings){
    double right = 0.0;
    double top = 0.0;
    double other = 0.0;
    double pressure = 0.0;

    findOutletFlows(flow, settings.dx, right, top, other);

    if(settings.isAirfoil){
        pressure = findFrontPressure(flow);
    }
    else{
        pressure = findInletPressure(flow);
    }

    speedFile << step << ',' << time << ',' << speed << ','
              << result.iterations << ',' << result.finalRms << ','
              << seconds << ',' << findInletFlow(flow, settings.dx) << ','
              << right + top + other << ',' << pressure << endl;
}// end saveTimeStep

//****************************************************************************
// Purpose: Save the RMS of every iteration of one time step.
//
// Parameters: convergenceFile - the file to write
//             step            - the time step number, starting at 1
//             residuals       - the RMS values
//             seconds         - the time when each RMS was reached
//             count           - number of values
//
// Pre:  convergenceFile is open.
//
// Post: One row is added to the file for each value.
//****************************************************************************
void saveResiduals(ofstream &convergenceFile, int step,
                   const double residuals[], const double seconds[],
                   int count){
    for(int k = 0; k < count; k++){
        convergenceFile << step << ',' << k << ',' << residuals[k] << ','
                        << seconds[k] << '\n';
    }
    convergenceFile.flush();        // keep the rows if the run is stopped
}// end saveResiduals

//****************************************************************************
// Purpose: Check that the optimizer did its job in one simulation.
//
// Parameters: history  - one Result for each time step
//             settings - the simulation
//
// Pre:  settings.timeSteps > 0
//
// Post: Prints PASS or FAIL for each check. Returns true if all passed.
//****************************************************************************
bool checkRun(const Result history[], const Settings &settings){
    int totalIterations = 0;
    int worseSteps = 0;
    double lastRms = history[settings.timeSteps - 1].finalRms;
    bool isRunning = false;
    bool isStable = false;
    bool isConverged = false;

    for(int k = 0; k < settings.timeSteps; k++){
        totalIterations += history[k].iterations;
        if(history[k].finalRms > history[k].initialRms){
            worseSteps++;
        }
    }

    isRunning = (totalIterations > 0);
    isStable = (worseSteps == 0);
    isConverged = (lastRms <= settings.tolerance);

    printCheck(isRunning);
    cout << "optimizer ran " << totalIterations << " iterations" << endl;
    printCheck(isStable);
    cout << worseSteps << " time steps got worse" << endl;
    printCheck(isConverged);
    cout << "last RMS " << lastRms << ", tolerance " << settings.tolerance
         << endl;

    cout << "  Time steps that stopped because of:";
    for(int r = 0; r < STOP_COUNT; r++){
        cout << " " << STOP_NAMES[r] << " "
             << countStops(history, settings.timeSteps, r);
    }
    cout << endl;

    return isRunning && isStable && isConverged;
}// end checkRun

//****************************************************************************
// Purpose: Print the start of a line for one check.
//
// Parameters: isPassed - true if the check passed
//
// Pre:  None
//
// Post: PASS or FAIL is printed.
//****************************************************************************
void printCheck(bool isPassed){
    if(isPassed){
        cout << "  PASS  ";
    }
    else{
        cout << "  FAIL  ";
    }
}// end printCheck
