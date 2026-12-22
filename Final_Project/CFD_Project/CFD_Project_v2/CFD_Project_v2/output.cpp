/*
    File:     output.cpp
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  Saves the flow, the time step history and the summary
              as CSV files in the results folder.
*/

#include <fstream>
#include <iomanip>
#include <cmath>
#include "output.h"
using namespace std;

void saveFlow(const string& filename, const Flow& flow,
              const Settings& settings){
    ofstream outfile;
    int k;

    outfile.open(filename);
    if(!outfile){
        stopWithError("Cannot save " + filename);
    }

    outfile << setprecision(12);
    outfile << "x,y,u,v,pressure,cell\n";

    for(int j = 0; j < flow.ny; j++){
        for(int i = 0; i < flow.nx; i++){
            k = flow.index(i, j);
            outfile << i * settings.dx << ',' << j * settings.dx << ','
                    << flow.u[k] << ',' << flow.v[k] << ','
                    << flow.p[k] << ',' << flow.cell[k] << '\n';
        }
    }

    outfile.close();
}

void saveHistory(const string& filename, const vector<Result>& history,
                 double dt){
    ofstream outfile;
    int steps = history.size();

    outfile.open(filename);
    if(!outfile){
        stopWithError("Cannot save " + filename);
    }

    outfile << setprecision(12);
    outfile << "step,sim_time_s,iterations,initial_rms,final_rms,"
            << "final_objective\n";

    for(int k = 0; k < steps; k++){
        outfile << k + 1 << ',' << (k + 1) * dt << ','
                << history[k].iterations << ','
                << history[k].initialRMS << ','
                << history[k].finalRMS << ','
                << history[k].objective << '\n';
    }

    outfile.close();
}

void addSummary(const string& filename, bool first, const string& geometry,
                const string& method, double rate,
                const vector<Result>& history, const Flow& flow,
                const Settings& settings, double seconds){
    ofstream outfile;
    double inletFlux = 0;
    double outletFlux = 0;
    double rightFlux = 0;            // out through outlets on the right
    double topFlux = 0;              // out through outlets on the top
    double otherFlux = 0;            // out through any other outlet
    double flux;
    int k;
    double bottom;
    double relativeError;
    double lastRMS = 0;
    int left;

    // The first simulation starts a new file. The others add to the end.
    if(first){
        outfile.open(filename, ios::trunc);
    }
    else{
        outfile.open(filename, ios::app);
    }
    if(!outfile){
        stopWithError("Cannot save " + filename);
    }

    outfile << setprecision(12);
    if(first){
        outfile << "geometry,method,learning_rate,steps,seconds,final_rms,"
                << "inlet_flux,outlet_flux,outlet_flux_right,"
                << "outlet_flux_top,outlet_flux_other,"
                << "relative_flux_error\n";
    }

    // Flow in through the inlets on the left edge.
    for(int j = 0; j < flow.ny; j++){
        left = flow.index(0, j);
        if(flow.cell[left] == INLET){
            inletFlux += flow.u[left] * settings.dx;
        }
    }

    // Flow out through every outlet cell, on any edge. The outward
    // direction is from the fluid cell next to the outlet into the
    // outlet. A right-edge outlet counts u, a top outlet counts v.
    for(int i = 0; i < flow.nx; i++){
        for(int j = 0; j < flow.ny; j++){
            k = flow.index(i, j);
            if(flow.cell[k] != OUTLET){
                continue;
            }

            if(i > 0 && flow.cell[flow.index(i - 1, j)] == FLUID){
                flux = flow.u[k] * settings.dx;          // flows +x
                rightFlux += flux;
            }
            else if(j > 0 && flow.cell[flow.index(i, j - 1)] == FLUID){
                flux = flow.v[k] * settings.dx;          // flows +y (up)
                topFlux += flux;
            }
            else if(i < flow.nx - 1
                    && flow.cell[flow.index(i + 1, j)] == FLUID){
                flux = -flow.u[k] * settings.dx;         // flows -x
                otherFlux += flux;
            }
            else if(j < flow.ny - 1
                    && flow.cell[flow.index(i, j + 1)] == FLUID){
                flux = -flow.v[k] * settings.dx;         // flows -y (down)
                otherFlux += flux;
            }
            else{
                flux = 0;                                // corner cell
            }
            outletFlux += flux;
        }
    }
    // Avoid dividing by zero when there is no inlet flow.
    bottom = fabs(inletFlux);
    if(bottom < 1e-12){
        bottom = 1e-12;
    }
    relativeError = fabs(outletFlux - inletFlux) / bottom;

    if(!history.empty()){
        lastRMS = history.back().finalRMS;
    }

    outfile << geometry << ',' << method << ',' << rate << ','
            << history.size() << ',' << seconds << ',' << lastRMS << ','
            << inletFlux << ',' << outletFlux << ','
            << rightFlux << ',' << topFlux << ',' << otherFlux << ','
            << relativeError << '\n';

    outfile.close();
}
