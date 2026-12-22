//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - Flow.cpp
//
// Purpose: The methods of the Flow class.
//****************************************************************************
#include "Flow.h"
#include "cfdData.h"
using namespace std;

//****************************************************************************
// Purpose: Make an empty grid.
//
// Parameters: None
//
// Pre:  None
//
// Post: The grid has no cells. Call setSize before using it.
//****************************************************************************
Flow::Flow(){
    nx = 0;
    ny = 0;
    cells = nullptr;
    u = nullptr;
    v = nullptr;
    p = nullptr;
}// end constructor

//****************************************************************************
// Purpose: Make a copy of another grid.
//
// Parameters: orig - the grid to copy
//
// Pre:  None
//
// Post: This grid has its own arrays with the same values.
//****************************************************************************
Flow::Flow(const Flow &orig){
    copyFrom(orig);
}// end copy constructor

//****************************************************************************
// Purpose: Free the arrays.
//
// Parameters: None
//
// Pre:  None
//
// Post: The memory is released.
//****************************************************************************
Flow::~Flow(){
    deleteArrays();
}// end destructor

//****************************************************************************
// Purpose: Replace this grid with a copy of another grid.
//
// Parameters: rhs - the grid to copy
//
// Pre:  None
//
// Post: This grid has its own arrays with the same values.
//****************************************************************************
Flow &Flow::operator=(const Flow &rhs){
    if(this != &rhs){               // a = a must not delete its own data
        deleteArrays();
        copyFrom(rhs);
    }

    return *this;
}// end operator=

//****************************************************************************
// Purpose: Change the size of the grid.
//
// Parameters: nx - number of columns
//             ny - number of rows
//
// Pre:  nx and ny are greater than 0.
//
// Post: Every cell is fluid with zero velocity and pressure. Old values are
//       lost.
//****************************************************************************
void Flow::setSize(int nx, int ny){
    deleteArrays();
    this->nx = nx;
    this->ny = ny;
    makeArrays();
}// end setSize

//****************************************************************************
// Purpose: Set the type of one cell.
//
// Parameters: k    - position of the cell, from getIndex
//             type - FLUID, WALL, INLET, OUTLET or FARFIELD
//
// Pre:  k is inside the grid.
//
// Post: The type is stored.
//****************************************************************************
void Flow::setCell(int k, int type){
    cells[k] = type;
}// end setCell

//****************************************************************************
// Purpose: Set the velocity and pressure of one cell.
//
// Parameters: k - position of the cell, from getIndex
//             u - x velocity, m/s
//             v - y velocity, m/s
//             p - pressure, Pa
//
// Pre:  k is inside the grid.
//
// Post: The values are stored.
//****************************************************************************
void Flow::setValues(int k, double u, double v, double p){
    this->u[k] = u;
    this->v[k] = v;
    this->p[k] = p;
}// end setValues

//****************************************************************************
// Purpose: Check the type of a cell that may be outside the grid.
//
// Parameters: i    - column of the cell
//             j    - row of the cell
//             type - the type to look for
//
// Pre:  None
//
// Post: Returns true if the cell is inside the grid and has this type.
//****************************************************************************
bool Flow::isType(int i, int j, int type) const{
    bool isMatch = false;

    if(i >= 0 && i < nx && j >= 0 && j < ny){
        isMatch = (cells[getIndex(i, j)] == type);
    }

    return isMatch;
}// end isType

//****************************************************************************
// Purpose: Count the cells of one type.
//
// Parameters: type - the type to count
//
// Pre:  None
//
// Post: Returns the number of cells.
//****************************************************************************
int Flow::countCells(int type) const{
    int total = 0;

    for(int k = 0; k < nx * ny; k++){
        if(cells[k] == type){
            total++;
        }
    }

    return total;
}// end countCells

//****************************************************************************
// Purpose: Make the arrays for the current size.
//
// Parameters: None
//
// Pre:  nx and ny are set, and the old arrays were deleted.
//
// Post: Every value is 0.
//****************************************************************************
void Flow::makeArrays(){
    int count = nx * ny;

    cells = new int[count];
    u = new double[count];
    v = new double[count];
    p = new double[count];

    for(int k = 0; k < count; k++){
        cells[k] = FLUID;
        setValues(k, 0.0, 0.0, 0.0);
    }
}// end makeArrays

//****************************************************************************
// Purpose: Delete the arrays.
//
// Parameters: None
//
// Pre:  None
//
// Post: The memory is released and the pointers are nullptr.
//****************************************************************************
void Flow::deleteArrays(){
    delete [] cells;
    delete [] u;
    delete [] v;
    delete [] p;
    cells = nullptr;
    u = nullptr;
    v = nullptr;
    p = nullptr;
}// end deleteArrays

//****************************************************************************
// Purpose: Copy the size and the values of another grid.
//
// Parameters: other - the grid to copy
//
// Pre:  The old arrays of this grid were deleted.
//
// Post: This grid has its own arrays with the same values.
//****************************************************************************
void Flow::copyFrom(const Flow &other){
    nx = other.nx;
    ny = other.ny;
    makeArrays();

    for(int k = 0; k < nx * ny; k++){
        cells[k] = other.cells[k];
        setValues(k, other.u[k], other.v[k], other.p[k]);
    }
}// end copyFrom
