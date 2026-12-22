//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - geometry.cpp
//
// Purpose: Reads a geometry file and builds the starting flow on the CPU.
//****************************************************************************
#include <fstream>
#include <string>
#include "geometry.h"
using namespace std;

const int MIN_GRID_SIZE = 4;        // fewest rows or columns allowed

// Function prototypes (only used in this file)
void checkGeometry(const Flow &flow, const string &filename);
void findOpening(const Flow &flow, int i, int j, int &low, int &high);
double findParabolaSpeed(double speed, int j, int low, int high);
double findStartSpeed(const Settings &settings, int j, int low, int high);
void applyBoundaries(Flow &flow, const Settings &settings);

//****************************************************************************
// Purpose: Load the cell types from a geometry file.
//
// Parameters: filename - the file to read
//             flow     - the grid to fill
//
// Pre:  The first line of the file is "nx ny". It is followed by ny rows of
//       nx cell types.
//
// Post: flow has the size and cell types from the file. Ends the program if
//       the file can not be opened or is not valid.
//****************************************************************************
void loadGeometry(const string &filename, Flow &flow){
    ifstream infile;
    int nx = 0;
    int ny = 0;
    int type = 0;

    infile.open(filename);
    if(!infile){
        stopWithError("Cannot open " + filename);
    }

    infile >> nx >> ny;
    if(!infile || nx < MIN_GRID_SIZE || ny < MIN_GRID_SIZE){
        stopWithError("Invalid geometry size in " + filename);
    }
    flow.setSize(nx, ny);

    // The first line of the file is the top of the picture, so the rows are
    // read from the highest j down to 0.
    for(int j = ny - 1; j >= 0; j--){
        for(int i = 0; i < nx; i++){
            infile >> type;
            if(!infile || type < FLUID || type > FARFIELD){
                stopWithError("Invalid cell in " + filename);
            }
            flow.setCell(flow.getIndex(i, j), type);
        }
    }

    infile.close();
    checkGeometry(flow, filename);
}// end loadGeometry

//****************************************************************************
// Purpose: Check that a grid has every type of cell that it needs.
//
// Parameters: flow     - the grid to check
//             filename - the file it came from, for the error message
//
// Pre:  None
//
// Post: Ends the program if there is no fluid, no inlet or no outlet.
//****************************************************************************
void checkGeometry(const Flow &flow, const string &filename){
    if(flow.countCells(FLUID) == 0 || flow.countCells(INLET) == 0
       || flow.countCells(OUTLET) == 0){
        stopWithError(filename + " must contain fluid, inlet and outlet");
    }
}// end checkGeometry

//****************************************************************************
// Purpose: Find the first and last row of an inlet opening.
//
// Parameters: flow - the grid
//             i, j - an inlet cell in the opening
//             low  - set to the first row
//             high - set to the last row
//
// Pre:  Cell (i, j) is an inlet.
//
// Post: low and high are set.
//****************************************************************************
void findOpening(const Flow &flow, int i, int j, int &low, int &high){
    low = j;
    high = j;

    while(flow.isType(i, low - 1, INLET)){
        low--;
    }
    while(flow.isType(i, high + 1, INLET)){
        high++;
    }
}// end findOpening

//****************************************************************************
// Purpose: Calculate the speed of water in one row of a pipe. It is fast in
//          the middle and slow near the walls (a parabola). boundaries.cl
//          uses the same formula.
//
// Parameters: speed - average speed in the pipe, m/s
//             j     - the row
//             low   - first row of the pipe
//             high  - last row of the pipe
//
// Pre:  low <= j <= high
//
// Post: Returns the speed.
//****************************************************************************
double findParabolaSpeed(double speed, int j, int low, int high){
    double y = j - low + 0.5;
    double height = high - low + 1;

    return 6.0 * speed * y * (height - y) / (height * height);
}// end findParabolaSpeed

//****************************************************************************
// Purpose: Find the starting speed of a cell.
//
// Parameters: settings - the simulation
//             j        - the row of the cell
//             low      - first row of the main pipe (water only)
//             high     - last row of the main pipe (water only)
//
// Pre:  None
//
// Post: Returns the starting speed for the airfoil, a parabola inside the
//       main water pipe, or 0 in the rest of the water pipe.
//****************************************************************************
double findStartSpeed(const Settings &settings, int j, int low, int high){
    double speed = 0.0;

    if(settings.isAirfoil){
        speed = settings.startSpeed;
    }
    else if(j >= low && j <= high){
        speed = findParabolaSpeed(settings.startSpeed, j, low, high);
    }

    return speed;
}// end findStartSpeed

//****************************************************************************
// Purpose: Set the starting values of the walls, inlets, outlets and
//          far-field cells. After this, boundaries.cl updates them.
//
// Parameters: flow     - the grid to change
//             settings - the simulation
//
// Pre:  flow was filled by loadGeometry.
//
// Post: Every boundary cell has its starting values.
//****************************************************************************
void applyBoundaries(Flow &flow, const Settings &settings){
    int k = 0;
    int low = 0;
    int high = 0;
    double speed = 0.0;

    for(int i = 0; i < flow.getNx(); i++){
        for(int j = 0; j < flow.getNy(); j++){
            k = flow.getIndex(i, j);

            switch(flow.getCell(k))
            {
                case WALL:
                    flow.setValues(k, 0.0, 0.0, 0.0);
                    break;
                case INLET:
                    speed = settings.startSpeed;
                    if(!settings.isAirfoil){
                        findOpening(flow, i, j, low, high);
                        speed = findParabolaSpeed(speed, j, low, high);
                    }
                    flow.setValues(k, speed, 0.0, 0.0);
                    break;
                case OUTLET:
                case FARFIELD:
                    flow.setValues(k, settings.startSpeed, 0.0, 0.0);
                    break;
                default:
                    break;
            }
        }
    }
}// end applyBoundaries

//****************************************************************************
// Purpose: Build the starting flow.
//
// Parameters: flow     - the grid to fill
//             settings - the simulation
//
// Pre:  flow was filled by loadGeometry.
//
// Post: Every cell has a starting velocity and zero pressure.
//****************************************************************************
void initializeFlow(Flow &flow, const Settings &settings){
    int low = 0;                    // an empty opening until one is found
    int high = -1;

    // Find the inlet of the main pipe on the left edge.
    for(int j = 0; j < flow.getNy(); j++){
        if(flow.isType(0, j, INLET)){
            if(high < 0){
                low = j;
            }
            high = j;
        }
    }

    // OpenMP splits the columns between the CPU cores.
    #pragma omp parallel for
    for(int i = 0; i < flow.getNx(); i++){
        for(int j = 0; j < flow.getNy(); j++){
            flow.setValues(flow.getIndex(i, j),
                           findStartSpeed(settings, j, low, high), 0.0, 0.0);
        }
    }

    applyBoundaries(flow, settings);
}// end initializeFlow
