//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - output.cpp
//
// Purpose: Measures the flow and saves the results as CSV files.
//****************************************************************************
#include <fstream>
#include <iomanip>
#include <cmath>
#include "output.h"
using namespace std;

const int CSV_DIGITS = 12;          // digits saved for each number
const double SMALLEST_FLOW = 1e-12; // avoids dividing by zero

//****************************************************************************
// Purpose: Add up the flow that enters through the left edge.
//
// Parameters: flow - the grid
//             dx   - size of a cell, m
//
// Pre:  None
//
// Post: Returns the flow rate, m^2/s.
//****************************************************************************
double findInletFlow(const Flow &flow, double dx){
    double total = 0.0;

    for(int j = 0; j < flow.getNy(); j++){
        if(flow.isType(0, j, INLET)){
            total += flow.getU(flow.getIndex(0, j)) * dx;
        }
    }

    return total;
}// end findInletFlow

//****************************************************************************
// Purpose: Add up the flow that leaves through the outlets. The fluid cell
//          next to an outlet shows which way the flow leaves.
//
// Parameters: flow  - the grid
//             dx    - size of a cell, m
//             right - set to the flow through the right side
//             top   - set to the flow through the top
//             other - set to the flow through the left side and the bottom
//
// Pre:  None
//
// Post: The three flow rates are set, m^2/s.
//****************************************************************************
void findOutletFlows(const Flow &flow, double dx, double &right, double &top,
                     double &other){
    int k = 0;

    right = 0.0;
    top = 0.0;
    other = 0.0;

    for(int i = 0; i < flow.getNx(); i++){
        for(int j = 0; j < flow.getNy(); j++){
            k = flow.getIndex(i, j);

            if(flow.getCell(k) == OUTLET){
                if(flow.isType(i - 1, j, FLUID)){
                    right += flow.getU(k) * dx;
                }
                else if(flow.isType(i, j - 1, FLUID)){
                    top += flow.getV(k) * dx;
                }
                else if(flow.isType(i + 1, j, FLUID)){
                    other -= flow.getU(k) * dx;
                }
                else if(flow.isType(i, j + 1, FLUID)){
                    other -= flow.getV(k) * dx;
                }
            }
        }
    }
}// end findOutletFlows

//****************************************************************************
// Purpose: Calculate the average pressure next to the inlet. The outlets have
//          zero pressure, so this is also the pressure drop of a pipe.
//
// Parameters: flow - the grid
//
// Pre:  Every inlet is on the left edge of the grid.
//
// Post: Returns the average pressure in Pa, or 0 if there is no inlet.
//****************************************************************************
double findInletPressure(const Flow &flow){
    double total = 0.0;
    double average = 0.0;
    int inletCells = 0;

    for(int j = 0; j < flow.getNy(); j++){
        if(flow.isType(0, j, INLET) && flow.isType(1, j, FLUID)){
            total += flow.getP(flow.getIndex(1, j));
            inletCells++;
        }
    }

    if(inletCells > 0){
        average = total / inletCells;
    }

    return average;
}// end findInletPressure

//****************************************************************************
// Purpose: Find the highest pressure on the front of an object, where the
//          fluid is stopped by it.
//
// Parameters: flow - the grid
//
// Pre:  None
//
// Post: Returns the pressure in Pa, or 0 if there is no object.
//****************************************************************************
double findFrontPressure(const Flow &flow){
    double highest = 0.0;
    double pressure = 0.0;
    bool isFound = false;

    for(int i = 0; i < flow.getNx(); i++){
        for(int j = 0; j < flow.getNy(); j++){
            // The fluid moves to the right, so the front faces left.
            if(flow.isType(i, j, FLUID) && flow.isType(i + 1, j, WALL)){
                pressure = flow.getP(flow.getIndex(i, j));
                if(!isFound || pressure > highest){
                    highest = pressure;
                    isFound = true;
                }
            }
        }
    }

    return highest;
}// end findFrontPressure

//****************************************************************************
// Purpose: Save the velocity and pressure of every cell.
//
// Parameters: filename - the file to write
//             flow     - the grid
//             dx       - size of a cell, m
//
// Pre:  None
//
// Post: The file has one row for each cell. Ends the program if the file can
//       not be opened.
//****************************************************************************
void saveFlow(const string &filename, const Flow &flow, double dx){
    ofstream outfile;
    int k = 0;

    outfile.open(filename);
    if(!outfile){
        stopWithError("Cannot save " + filename);
    }

    outfile << setprecision(CSV_DIGITS);
    outfile << "x,y,u,v,pressure,cell\n";

    for(int j = 0; j < flow.getNy(); j++){
        for(int i = 0; i < flow.getNx(); i++){
            k = flow.getIndex(i, j);
            outfile << i * dx << ',' << j * dx << ','
                    << flow.getU(k) << ',' << flow.getV(k) << ','
                    << flow.getP(k) << ',' << flow.getCell(k) << '\n';
        }
    }

    outfile.close();
}// end saveFlow

//****************************************************************************
// Purpose: Save what the optimizer did in every time step.
//
// Parameters: filename - the file to write
//             history  - one Result for each time step
//             steps    - number of time steps
//             dt       - size of a time step, s
//
// Pre:  None
//
// Post: The file has one row for each time step. Ends the program if the
//       file can not be opened.
//****************************************************************************
void saveHistory(const string &filename, const Result history[], int steps,
                 double dt){
    ofstream outfile;

    outfile.open(filename);
    if(!outfile){
        stopWithError("Cannot save " + filename);
    }

    outfile << setprecision(CSV_DIGITS);
    outfile << "step,sim_time_s,iterations,initial_rms,final_rms,"
            << "final_objective\n";

    for(int k = 0; k < steps; k++){
        outfile << k + 1 << ',' << (k + 1) * dt << ','
                << history[k].iterations << ','
                << history[k].initialRms << ','
                << history[k].finalRms << ','
                << history[k].loss << '\n';
    }

    outfile.close();
}// end saveHistory

//****************************************************************************
// Purpose: Add one simulation to the summary file.
//
// Parameters: filename - the file to write
//             isFirst  - true for the first simulation of the program
//             run      - the names of the simulation
//             settings - the simulation
//             flow     - the final flow
//             lastRms  - the RMS at the end of the last time step
//             seconds  - how long the simulation took to run
//
// Pre:  None
//
// Post: The first simulation starts a new file. The others add a row to it.
//       Ends the program if the file can not be opened.
//****************************************************************************
void addSummary(const string &filename, bool isFirst, const RunInfo &run,
                const Settings &settings, const Flow &flow, double lastRms,
                double seconds){
    ofstream outfile;
    double inlet = findInletFlow(flow, settings.dx);
    double outlet = 0.0;
    double right = 0.0;
    double top = 0.0;
    double other = 0.0;
    double error = 0.0;

    findOutletFlows(flow, settings.dx, right, top, other);
    outlet = right + top + other;
    error = fabs(outlet - inlet) / fmax(fabs(inlet), SMALLEST_FLOW);

    if(isFirst){
        outfile.open(filename);
    }
    else{
        outfile.open(filename, ios::app);
    }
    if(!outfile){
        stopWithError("Cannot save " + filename);
    }

    outfile << setprecision(CSV_DIGITS);
    if(isFirst){
        outfile << "geometry,input,method,learning_rate,steps,seconds,"
                << "final_rms,inlet_flux,outlet_flux,outlet_flux_right,"
                << "outlet_flux_top,outlet_flux_other,"
                << "relative_flux_error\n";
    }

    outfile << run.geometry << ',' << run.input << ',' << run.method << ','
            << settings.learningRate << ',' << settings.timeSteps << ','
            << seconds << ',' << lastRms << ',' << inlet << ','
            << outlet << ',' << right << ',' << top << ',' << other << ','
            << error << '\n';

    outfile.close();
}// end addSummary
