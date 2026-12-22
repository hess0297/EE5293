/*
    File:     geometry.cpp
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  Reads the geometry files and builds the starting flow.
              initializeFlow uses OpenMP to fill large grids in parallel
              on the CPU cores.
*/

#include <fstream>
#include <string>
#include <omp.h>
#include "geometry.h"
using namespace std;

Flow loadGeometry(const string& filename){
    ifstream infile;
    Flow flow;
    int count;
    int code;
    int inletCount = 0;
    int outletCount = 0;

    infile.open(filename);
    if(!infile){
        stopWithError("Cannot open " + filename);
    }

    infile >> flow.nx >> flow.ny;
    if(!infile || flow.nx < 4 || flow.ny < 4){
        stopWithError("Invalid geometry size in " + filename);
    }

    // Make room for every cell.
    count = flow.nx * flow.ny;
    flow.cell.resize(count);
    flow.u.assign(count, 0.0);
    flow.v.assign(count, 0.0);
    flow.p.assign(count, 0.0);

    // The file is written one row (j) at a time, with i going across.
    for(int j = 0; j < flow.ny; j++){
        for(int i = 0; i < flow.nx; i++){
            code = -1;
            infile >> code;
            if(!infile || code < FLUID || code > FARFIELD){
                stopWithError("Invalid cell in " + filename);
            }

            flow.cell[flow.index(i, j)] = code;

            if(code == FLUID){
                flow.fluidCells++;
            }
            if(code == INLET){
                inletCount++;
            }
            if(code == OUTLET){
                outletCount++;
            }
        }
    }
    infile.close();

    if(flow.fluidCells == 0 || inletCount == 0 || outletCount == 0){
        stopWithError("Geometry must contain fluid, inlet and outlet");
    }

    return flow;
}

// The boundary values are only set on the CPU for the starting flow.
// After that, kernels/boundaries.cl updates them on the GPU.
void applyBoundaries(Flow& flow, const Settings& settings){
    int inletCount = 0;
    int k;
    int code;
    double height;
    double y;

    // Count the inlet cells on the left edge to get the channel height.
    for(int j = 0; j < flow.ny; j++){
        if(flow.cell[flow.index(0, j)] == INLET){
            inletCount++;
        }
    }
    if(inletCount == 0){
        stopWithError("Missing inlet");
    }
    height = inletCount * settings.dx;

    for(int i = 0; i < flow.nx; i++){
        for(int j = 0; j < flow.ny; j++){
            k = flow.index(i, j);
            code = flow.cell[k];

            if(code == WALL){
                flow.u[k] = 0;
                flow.v[k] = 0;
                flow.p[k] = 0;
            }

            if(code == INLET || code == FARFIELD){
                flow.u[k] = settings.initialSpeed;

                // Water enters with a parabolic (curved) speed profile.
                if(!settings.externalFlow && code == INLET){
                    y = (j + 0.5) * settings.dx;
                    flow.u[k] = 6.0 * settings.initialSpeed * y
                                * (height - y) / (height * height);
                }

                flow.v[k] = 0;
                if(code == FARFIELD){
                    flow.p[k] = 0;
                }
            }

            if(code == OUTLET){
                flow.u[k] = settings.initialSpeed;
                flow.v[k] = 0;
                flow.p[k] = 0;
            }
        }
    }
}

void initializeFlow(Flow& flow, const Settings& settings){
    int k;

    // OpenMP splits the i loop across the CPU cores. Each thread gets
    // its own copy of k (private). This only runs in parallel for big
    // grids, because starting threads takes time.
    #pragma omp parallel for private(k) if(flow.nx * flow.ny > 10000)
    for(int i = 0; i < flow.nx; i++){
        for(int j = 0; j < flow.ny; j++){
            k = flow.index(i, j);
            flow.u[k] = settings.initialSpeed;
            flow.v[k] = 0;
            flow.p[k] = 0;
        }
    }

    applyBoundaries(flow, settings);
}
