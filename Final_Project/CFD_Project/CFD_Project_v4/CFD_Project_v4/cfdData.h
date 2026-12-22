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
struct Settings{
    double density = 1.0;            // kg/m^3
    double viscosity = 0.02;         // kinematic viscosity, m^2/s
    double inletSpeed = 0.2;         // largest inlet speed, m/s
    double initialSpeed = 0.2;       // inlet speed at the start, m/s
    bool externalFlow = false;       // true = airfoil, false = water pipe
    double dx = 0.025;               // grid cell size, m
    double dt = 0.002;               // time step size, s
    double continuityWeight = 2.0;   // weight on the continuity residual
    double learningRate = 0.1;       // first step size the optimizer tries
    double tolerance = 0.001;        // stop when the RMS residual is this small
    int timeSteps = 6;
    int maxIterations = 20;          // optimizer iterations per time step
    int maxLineSearch = 12;          // how many times a step can be halved
};

// The flow on the grid. The grid is stored in 1D arrays (vectors).
// Cell (i, j) is stored at position i * ny + j.
struct Flow{
    int nx = 0;                      // number of cells across (x)
    int ny = 0;                      // number of cells up (y)
    int fluidCells = 0;              // how many cells are FLUID
    vector<int> cell;                // cell type of every cell
    vector<double> u;                // x velocity
    vector<double> v;                // y velocity
    vector<double> p;                // pressure

    int index(int i, int j) const {return i * ny + j;}
};

// What the optimizer did during one time step.
struct Result{
    int iterations = 0;
    double initialRMS = 0;
    double finalRMS = 0;
    double objective = 0;
};

/*
    stopWithError: prints an error message and ends the program.
    (It is written in main.cpp.)
    Precondition:  message describes what went wrong
    Postcondition: the program ends with exit code 1
*/
void stopWithError(const string& message);

#endif
