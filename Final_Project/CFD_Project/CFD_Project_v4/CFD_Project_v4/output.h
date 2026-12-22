/*
    File:     output.h
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  Functions that save the results to CSV files.
*/

#ifndef OUTPUT_H
#define OUTPUT_H

#include <string>
#include <vector>
#include "cfdData.h"
using namespace std;

/*
    saveFlow: saves the final velocity and pressure of every cell.
    Precondition:  flow holds the final flow (downloaded from the GPU)
    Postcondition: filename has one row per cell: x, y, u, v, pressure, cell
*/
void saveFlow(const string& filename, const Flow& flow,
              const Settings& settings);

/*
    saveHistory: saves one row for every time step.
    Precondition:  history has one Result per time step
    Postcondition: filename has the iterations and RMS of each step
*/
void saveHistory(const string& filename, const vector<Result>& history,
                 double dt);

/*
    addSummary: adds one row for a finished simulation to summary.csv.
    Precondition:  first is true for the first simulation of the run
    Postcondition: if first, the file is started over with a header row;
                   otherwise the row is added to the end of the file
*/
void addSummary(const string& filename, bool first, const string& geometry,
                const string& method, double rate,
                const vector<Result>& history, const Flow& flow,
                const Settings& settings, double seconds);

#endif
