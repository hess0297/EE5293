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

    // The file is written one row at a time, with i going across.
    // The FIRST line of the file is the TOP of the picture, so it is
    // stored as the highest j. This way "up" in the file is +y in the
    // simulation and in the plots (a branch drawn going up has v > 0).
    for(int row = 0; row < flow.ny; row++){
        int j = flow.ny - 1 - row;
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
    int k;
    int code;
    int low;
    int high;
    double height;
    double y;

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

                // Water enters with a parabolic (curved) speed profile
                // across its own opening (the same formula as
                // kernels/boundaries.cl).
                if(!settings.externalFlow && code == INLET){
                    low = j;
                    high = j;
                    while(low > 0 && flow.cell[flow.index(i, low - 1)] == INLET){
                        low--;
                    }
                    while(high < flow.ny - 1
                          && flow.cell[flow.index(i, high + 1)] == INLET){
                        high++;
                    }
                    y = (j - low) + 0.5;
                    height = high - low + 1;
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
    int low = -1;
    int high = -1;
    double y;
    double height;

    // Water: find the inlet opening on the left edge (rows low to high).
    if(!settings.externalFlow){
        for(int j = 0; j < flow.ny; j++){
            if(flow.cell[flow.index(0, j)] == INLET){
                if(low < 0){
                    low = j;
                }
                high = j;
            }
        }
    }

    // OpenMP splits the i loop across the CPU cores. Each thread gets
    // its own copies of k and y (private). This only runs in parallel for
    // big grids, because starting threads takes time.
    #pragma omp parallel for private(k, y, height) if(flow.nx * flow.ny > 10000)
    for(int i = 0; i < flow.nx; i++){
        for(int j = 0; j < flow.ny; j++){
            k = flow.index(i, j);
            flow.u[k] = settings.initialSpeed;
            flow.v[k] = 0;
            flow.p[k] = 0;

            // Water starts as fully developed pipe flow: the inlet's
            // parabola in every column of the main pipe, and still water
            // everywhere else (the vertical branch). Starting with the
            // same speed everywhere gives a flat profile that needs a
            // pipe hundreds of cells long to become parabolic, and it
            // pushes water sideways across the branch.
            if(!settings.externalFlow){
                if(low >= 0 && j >= low && j <= high){
                    y = (j - low) + 0.5;
                    height = high - low + 1;
                    flow.u[k] = 6.0 * settings.initialSpeed * y
                                * (height - y) / (height * height);
                }
                else{
                    flow.u[k] = 0;
                }
            }
        }
    }

    applyBoundaries(flow, settings);
}
