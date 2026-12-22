/*
    File:     cfdData.h
    Author:   Tim Hess
    Class:    EE 5239 - Final Project (CFD with optimization on the GPU)
    Date:     12/21/2026

    Purpose:  The constants and structures that every other file uses.
              - cell type numbers from the geometry files
              - optimization method numbers
              - Settings: the numbers that describe one simulation
              - Flow:     the grid of velocity and pressure values
              - Result:   what happened during one time step
*/

#ifndef CFDDATA_H
#define CFDDATA_H

#include <string>
#include <vector>
using namespace std;

// Cell type numbers used in the geometry text files.
// The same numbers are #defined in kernels/physics.cl.
const int FLUID = 0;
const int WALL = 1;
const int INLET = 2;
const int OUTLET = 3;
const int FARFIELD = 4;          // outer edge of the air box (airfoil case)

// Optimization method numbers.
const int COORDINATE_DESCENT = 0;
const int GRADIENT_DESCENT = 1;
const int CONJUGATE_GRADIENT = 2;

// Everything needed to describe one simulation.
// makeSettings() in main.cpp gives every member a value.
struct Settings{
    double density;              // kg/m^3
    double viscosity;            // kinematic viscosity, m^2/s
    double inletSpeed;           // largest inlet speed, m/s
    double initialSpeed;         // inlet speed at the start, m/s
    bool externalFlow;           // true = airfoil, false = water pipe
    double dx;                   // grid cell size, m
    double dt;                   // time step size, s
    double continuityWeight;     // weight on the continuity residual
    double learningRate;         // first step size the optimizer tries
    double tolerance;            // stop when the RMS residual is this small
    int timeSteps;
    int maxIterations;           // optimizer iterations per time step
    int maxLineSearch;           // how many times a step can be halved
};

// The flow on the grid. The grid is stored in 1D arrays (vectors).
// Cell (i, j) is stored at position i * ny + j.
// loadGeometry() in geometry.cpp fills in every member.
struct Flow{
    int nx;                      // number of cells across (x)
    int ny;                      // number of cells up (y)
    int fluidCells;              // how many cells are FLUID
    vector<int> cell;            // cell type of every cell
    vector<double> u;            // x velocity
    vector<double> v;            // y velocity
    vector<double> p;            // pressure

    int index(int i, int j) const {return i * ny + j;}
};

// What the optimizer did during one time step.
// optimize() in optimizer.cpp fills in every member.
struct Result{
    int iterations;
    double initialRMS;
    double finalRMS;
    double objective;
};

/*
    stopWithError: prints an error message and ends the program.
    (It is written in main.cpp.)
    Precondition:  message describes what went wrong
    Postcondition: the program ends with exit code 1
*/
void stopWithError(const string& message);

#endif
