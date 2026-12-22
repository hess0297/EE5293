//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - main.cpp
//
// Purpose: Simulates water in a pipe and air around an airfoil on the GPU.
//          Each one is tested with a step and a ramp in the inlet speed, and
//          each test is solved with three optimization methods.
//****************************************************************************
#include <iostream>
#include <fstream>
#include <string>
#include <cstdlib>
#include <omp.h>
#include "cfdData.h"
#include "Gpu.h"
#include "simulation.h"
using namespace std;

// ----- Settings you can change ---------------------------------------------

const int GRID_SCALE = 1;           // 1, 2 or 4 (4 is the finest grid)

// The most optimizer iterations in each time step. Keep them the same, so the
// comparison of the methods is fair. They are high, so each method stops
// because it reached the tolerance or stopped improving.
const int COORDINATE_ITERATIONS = 5000;
const int GRADIENT_ITERATIONS = 5000;
const int CONJUGATE_ITERATIONS = 5000;

const double LEARNING_RATE = 0.1;
const double TOLERANCE = 1e-5;      // a larger one skips most of the ramp

// true = run every case with all of the TEST_RATES
const bool COMPARE_LEARNING_RATES = false;
const int RATE_COUNT = 3;
const double TEST_RATES[RATE_COUNT] = {0.1, 1.0, 0.01};

// Water pipe. The ramp is an acceleration of 0.25 m/s^2.
const double WATER_START_SPEED = 0.05;     // m/s
const double WATER_END_SPEED = 0.10;       // m/s
const double WATER_CHANGE_START = 0.05;    // s
const double WATER_STEP_TIME = 0.01;       // s, 5 time steps
const double WATER_RAMP_TIME = 0.2;        // s, 100 time steps
const double WATER_DURATION = 0.5;         // s
const int WATER_INTERVALS = 250;           // time steps at GRID_SCALE 1

// Airfoil. The ramp is an acceleration of 500 m/s^2. A real aircraft is much
// slower, but this lets the air react during a short simulation.
const double AIRFOIL_START_SPEED = 20.0;   // m/s
const double AIRFOIL_END_SPEED = 25.0;     // m/s
const double AIRFOIL_CHANGE_START = 0.002; // s
const double AIRFOIL_STEP_TIME = 0.0002;   // s, 6 time steps
const double AIRFOIL_RAMP_TIME = 0.01;     // s, 300 time steps
const double AIRFOIL_DURATION = 0.02;      // s
const int AIRFOIL_INTERVALS = 600;         // time steps at GRID_SCALE 1

// ----- Settings that normally stay the same --------------------------------

const double WATER_DENSITY = 998.0;        // kg/m^3
const double WATER_VISCOSITY = 1.0e-6;     // m^2/s
const double WATER_CELL_SIZE = 0.0005;     // m, at GRID_SCALE 1
const double AIR_DENSITY = 1.225;          // kg/m^3
const double AIR_VISCOSITY = 1.5e-5;       // m^2/s
const double AIR_CELL_SIZE = 0.002;        // m, at GRID_SCALE 1

const int MAX_LINE_SEARCH = 12;            // step sizes to try
const double CONTINUITY_WEIGHT = 2.0;

// The Courant number (CFL) is how many cells the flow crosses in one time
// step. Above this limit the time steps are too large to be accurate.
const double MAX_CFL = 0.5;

// Function prototypes
void checkResultsFolder();
void checkAllSettings();
void checkSettings(const Settings &settings);
double findCfl(const Settings &settings);
string getGeometryName(int geometry);
string getInputName(int input);
string getMethodName(int method);
int getMaxIterations(int method);
void setWater(Settings &settings, int input);
void setAirfoil(Settings &settings, int input);
Settings makeSettings(int geometry, int input, double learningRate);
RunInfo makeRunInfo(int geometry, int input, int method,
                    double learningRate);
int runCase(Gpu &gpu, int geometry, int input, double learningRate,
            bool isFirst);
int runAllCases(Gpu &gpu, double learningRate, bool isFirst);

int main(){
    Gpu gpu;
    int passedRuns = 0;
    int totalRuns = GEOMETRY_COUNT * INPUT_COUNT * METHOD_COUNT;

    cout << "OpenMP max CPU threads: " << omp_get_max_threads() << endl;
    checkAllSettings();
    checkResultsFolder();
    gpu.start();

    if(COMPARE_LEARNING_RATES){
        totalRuns = totalRuns * RATE_COUNT;
        for(int r = 0; r < RATE_COUNT; r++){
            passedRuns += runAllCases(gpu, TEST_RATES[r], r == 0);
        }
    }
    else{
        passedRuns = runAllCases(gpu, LEARNING_RATE, true);
    }

    cout << "\nFinished. Results are in the results folder." << endl;
    cout << "Optimizer checks passed: " << passedRuns << " of " << totalRuns
         << " simulations" << endl;

    return 0;
}// end main

//****************************************************************************
// Purpose: Print an error message and end the program.
//
// Parameters: message - what went wrong
//
// Pre:  None
//
// Post: The program ends with exit code 1.
//****************************************************************************
void stopWithError(const string &message){
    cout << "ERROR: " << message << endl;
    exit(1);
}// end stopWithError

//****************************************************************************
// Purpose: Check that the results folder exists by writing a small file.
//
// Parameters: None
//
// Pre:  None
//
// Post: Ends the program if the file can not be written.
//****************************************************************************
void checkResultsFolder(){
    ofstream testFile;

    testFile.open("results/test.txt");
    if(!testFile){
        stopWithError("Cannot write results/test.txt. Make a folder called "
                      "results in the project folder.");
    }
    testFile << "The program can write to this folder.\n";
    testFile.close();
}// end checkResultsFolder

//****************************************************************************
// Purpose: Check the settings of every case before the first one starts, so
//          a mistake does not show up after a long run.
//
// Parameters: None
//
// Pre:  None
//
// Post: Ends the program if a setting is not valid.
//****************************************************************************
void checkAllSettings(){
    for(int geometry = 0; geometry < GEOMETRY_COUNT; geometry++){
        for(int input = 0; input < INPUT_COUNT; input++){
            checkSettings(makeSettings(geometry, input, LEARNING_RATE));
        }
    }

    for(int method = 0; method < METHOD_COUNT; method++){
        if(getMaxIterations(method) < 1){
            stopWithError("Every method needs at least 1 iteration");
        }
    }
}// end checkAllSettings

//****************************************************************************
// Purpose: Check the settings of one simulation.
//
// Parameters: settings - the simulation
//
// Pre:  None
//
// Post: Ends the program if a setting is not valid.
//****************************************************************************
void checkSettings(const Settings &settings){
    if(settings.timeSteps < 2 || settings.dt <= 0.0 || settings.dx <= 0.0
       || settings.changeTime <= 0.0 || settings.learningRate <= 0.0){
        stopWithError("Invalid settings for " + settings.geometryFile);
    }
    if(findCfl(settings) > MAX_CFL){
        stopWithError("Time step too large for " + settings.geometryFile
                      + ". Increase the number of intervals.");
    }
}// end checkSettings

//****************************************************************************
// Purpose: Calculate the largest Courant number of the inlet.
//
// Parameters: settings - the simulation
//
// Pre:  settings.dx > 0
//
// Post: Returns the Courant number.
//****************************************************************************
double findCfl(const Settings &settings){
    double fastest = settings.endSpeed;

    if(settings.startSpeed > fastest){
        fastest = settings.startSpeed;
    }

    return fastest * settings.dt / settings.dx;
}// end findCfl

//****************************************************************************
// Purpose: Get the name of a geometry for the file names.
//
// Parameters: geometry - WATER_PIPE or AIRFOIL
//
// Pre:  None
//
// Post: Returns the name.
//****************************************************************************
string getGeometryName(int geometry){
    string name = "water_pipe";

    if(geometry == AIRFOIL){
        name = "airfoil";
    }

    return name;
}// end getGeometryName

//****************************************************************************
// Purpose: Get the name of an input for the file names.
//
// Parameters: input - STEP_INPUT or RAMP_INPUT
//
// Pre:  None
//
// Post: Returns the name.
//****************************************************************************
string getInputName(int input){
    string name = "step";

    if(input == RAMP_INPUT){
        name = "ramp";
    }

    return name;
}// end getInputName

//****************************************************************************
// Purpose: Get the name of an optimization method for the file names.
//
// Parameters: method - the optimization method
//
// Pre:  None
//
// Post: Returns the name.
//****************************************************************************
string getMethodName(int method){
    string name = "";

    switch(method)
    {
        case COORDINATE_DESCENT:
            name = "coordinate_descent";
            break;
        case GRADIENT_DESCENT:
            name = "gradient_descent";
            break;
        default:
            name = "nonlinear_conjugate_gradient";
            break;
    }

    return name;
}// end getMethodName

//****************************************************************************
// Purpose: Get the iteration limit of an optimization method.
//
// Parameters: method - the optimization method
//
// Pre:  None
//
// Post: Returns the most iterations allowed in one time step.
//****************************************************************************
int getMaxIterations(int method){
    int iterations = 0;

    switch(method)
    {
        case COORDINATE_DESCENT:
            iterations = COORDINATE_ITERATIONS;
            break;
        case GRADIENT_DESCENT:
            iterations = GRADIENT_ITERATIONS;
            break;
        default:
            iterations = CONJUGATE_ITERATIONS;
            break;
    }

    return iterations;
}// end getMaxIterations

//****************************************************************************
// Purpose: Fill in the settings that are special for the water pipe.
//
// Parameters: settings - the settings to change
//             input    - STEP_INPUT or RAMP_INPUT
//
// Pre:  None
//
// Post: The water settings are filled in. A finer grid gets more time steps,
//       so the Courant number stays the same.
//****************************************************************************
void setWater(Settings &settings, int input){
    settings.isAirfoil = false;
    settings.density = WATER_DENSITY;
    settings.viscosity = WATER_VISCOSITY;
    settings.dx = WATER_CELL_SIZE / GRID_SCALE;
    settings.dt = WATER_DURATION / (WATER_INTERVALS * GRID_SCALE);
    settings.timeSteps = WATER_INTERVALS * GRID_SCALE + 1;
    settings.startSpeed = WATER_START_SPEED;
    settings.endSpeed = WATER_END_SPEED;
    settings.changeStart = WATER_CHANGE_START;

    if(input == STEP_INPUT){
        settings.changeTime = WATER_STEP_TIME;
    }
    else{
        settings.changeTime = WATER_RAMP_TIME;
    }
}// end setWater

//****************************************************************************
// Purpose: Fill in the settings that are special for the airfoil.
//
// Parameters: settings - the settings to change
//             input    - STEP_INPUT or RAMP_INPUT
//
// Pre:  None
//
// Post: The airfoil settings are filled in. A finer grid gets more time
//       steps, so the Courant number stays the same.
//****************************************************************************
void setAirfoil(Settings &settings, int input){
    settings.isAirfoil = true;
    settings.density = AIR_DENSITY;
    settings.viscosity = AIR_VISCOSITY;
    settings.dx = AIR_CELL_SIZE / GRID_SCALE;
    settings.dt = AIRFOIL_DURATION / (AIRFOIL_INTERVALS * GRID_SCALE);
    settings.timeSteps = AIRFOIL_INTERVALS * GRID_SCALE + 1;
    settings.startSpeed = AIRFOIL_START_SPEED;
    settings.endSpeed = AIRFOIL_END_SPEED;
    settings.changeStart = AIRFOIL_CHANGE_START;

    if(input == STEP_INPUT){
        settings.changeTime = AIRFOIL_STEP_TIME;
    }
    else{
        settings.changeTime = AIRFOIL_RAMP_TIME;
    }
}// end setAirfoil

//****************************************************************************
// Purpose: Fill in the settings of one simulation.
//
// Parameters: geometry     - WATER_PIPE or AIRFOIL
//             input        - STEP_INPUT or RAMP_INPUT
//             learningRate - the first step size of the optimizer
//
// Pre:  GRID_SCALE, WATER_INTERVALS and AIRFOIL_INTERVALS are above 0.
//
// Post: Returns the settings. runCase sets maxIterations for each method.
//****************************************************************************
Settings makeSettings(int geometry, int input, double learningRate){
    Settings settings;

    settings.maxIterations = 0;
    settings.maxLineSearch = MAX_LINE_SEARCH;
    settings.learningRate = learningRate;
    settings.tolerance = TOLERANCE;
    settings.continuityWeight = CONTINUITY_WEIGHT;

    // For example geometry_airfoil.txt or geometry_airfoil_x2.txt
    settings.geometryFile = "geometry_" + getGeometryName(geometry);
    if(GRID_SCALE > 1){
        settings.geometryFile += "_x" + to_string(GRID_SCALE);
    }
    settings.geometryFile += ".txt";

    if(geometry == AIRFOIL){
        setAirfoil(settings, input);
    }
    else{
        setWater(settings, input);
    }

    return settings;
}// end makeSettings

//****************************************************************************
// Purpose: Make the names used in the output files.
//
// Parameters: geometry     - WATER_PIPE or AIRFOIL
//             input        - STEP_INPUT or RAMP_INPUT
//             method       - the optimization method
//             learningRate - the first step size of the optimizer
//
// Pre:  None
//
// Post: Returns the names.
//****************************************************************************
RunInfo makeRunInfo(int geometry, int input, int method,
                    double learningRate){
    RunInfo run;

    run.geometry = getGeometryName(geometry);
    run.input = getInputName(input);
    run.method = getMethodName(method);
    run.fileName = run.geometry + "_" + run.input + "_" + run.method + "_lr_"
                   + to_string(learningRate);

    return run;
}// end makeRunInfo

//****************************************************************************
// Purpose: Run one geometry and one input with every optimization method.
//
// Parameters: gpu          - the graphics card
//             geometry     - WATER_PIPE or AIRFOIL
//             input        - STEP_INPUT or RAMP_INPUT
//             learningRate - the first step size of the optimizer
//             isFirst      - true for the first case of the program
//
// Pre:  gpu.start() was called.
//
// Post: The results are saved. Returns how many simulations passed.
//****************************************************************************
int runCase(Gpu &gpu, int geometry, int input, double learningRate,
            bool isFirst){
    Settings settings = makeSettings(geometry, input, learningRate);
    RunInfo run;
    int passedRuns = 0;

    cout << "\nCase: " << getGeometryName(geometry) << ", "
         << getInputName(input) << endl;
    cout << "Inlet speed: " << settings.startSpeed << " to "
         << settings.endSpeed << " m/s in " << settings.changeTime << " s\n";
    cout << "Time steps: " << settings.timeSteps << " of " << settings.dt
         << " s" << endl;
    cout << "Largest inlet CFL: " << findCfl(settings) << endl;

    for(int method = 0; method < METHOD_COUNT; method++){
        settings.maxIterations = getMaxIterations(method);
        run = makeRunInfo(geometry, input, method, learningRate);

        if(runSimulation(gpu, settings, run, method,
                         isFirst && method == 0)){
            passedRuns++;
        }
    }

    return passedRuns;
}// end runCase

//****************************************************************************
// Purpose: Run every geometry with every input.
//
// Parameters: gpu          - the graphics card
//             learningRate - the first step size of the optimizer
//             isFirst      - true the first time this function is called
//
// Pre:  gpu.start() was called.
//
// Post: The results are saved. Returns how many simulations passed.
//****************************************************************************
int runAllCases(Gpu &gpu, double learningRate, bool isFirst){
    int passedRuns = 0;
    bool isFirstCase = isFirst;

    for(int geometry = 0; geometry < GEOMETRY_COUNT; geometry++){
        for(int input = 0; input < INPUT_COUNT; input++){
            passedRuns += runCase(gpu, geometry, input, learningRate,
                                  isFirstCase);
            isFirstCase = false;
        }
    }

    return passedRuns;
}// end runAllCases
