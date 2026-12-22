//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - cfdData.h
//
// Purpose: The constants and structures that the other files share.
//****************************************************************************
#ifndef CFDDATA_H
#define CFDDATA_H

#include <string>
using namespace std;

// Cell types used in the geometry files. These must match physics.cl.
const int FLUID = 0;
const int WALL = 1;
const int INLET = 2;
const int OUTLET = 3;
const int FARFIELD = 4;             // outer edge of the air box

// The two geometries.
const int WATER_PIPE = 0;
const int AIRFOIL = 1;
const int GEOMETRY_COUNT = 2;

// The two ways that the inlet speed can change.
const int STEP_INPUT = 0;           // almost all at once
const int RAMP_INPUT = 1;           // slowly, with a constant acceleration
const int INPUT_COUNT = 2;

// The three optimization methods.
const int COORDINATE_DESCENT = 0;
const int GRADIENT_DESCENT = 1;
const int CONJUGATE_GRADIENT = 2;
const int METHOD_COUNT = 3;

// Why an optimizer stopped in a time step.
const int STOP_TOLERANCE = 0;       // the RMS reached the tolerance
const int STOP_STALLED = 1;         // the loss barely improved anymore
const int STOP_NO_STEP = 2;         // no step lowered the loss
const int STOP_LIMIT = 3;           // it ran out of iterations
const int STOP_COUNT = 4;
const string STOP_NAMES[STOP_COUNT] = {"tolerance", "stalled", "no_step",
                                       "limit"};

// Everything needed to describe one simulation. makeSettings in main.cpp
// fills in every member.
struct Settings{
    string geometryFile;
    bool isAirfoil;                 // false for the water pipe
    double density;                 // kg/m^3
    double viscosity;               // kinematic viscosity, m^2/s
    double startSpeed;              // inlet speed before the change, m/s
    double endSpeed;                // inlet speed after the change, m/s
    double changeStart;             // when the speed starts to change, s
    double changeTime;              // how long the change takes, s
    double dx;                      // size of a grid cell, m
    double dt;                      // size of a time step, s
    int timeSteps;
    int maxIterations;              // optimizer iterations per time step
    int maxLineSearch;              // how many step sizes to try
    double learningRate;            // first step size to try
    double tolerance;               // stop when the RMS is this small
    double continuityWeight;        // weight of the continuity residual
};

// The names used in the output files of one simulation.
struct RunInfo{
    string geometry;
    string input;
    string method;
    string fileName;                // all of the names joined together
};

// What the optimizer did during one time step.
struct Result{
    int iterations;
    double initialRms;
    double finalRms;
    double loss;
    double seconds;                 // time used by the optimizer
    int stopReason;                 // STOP_TOLERANCE, STOP_STALLED, ...
};

void stopWithError(const string &message);

#endif
