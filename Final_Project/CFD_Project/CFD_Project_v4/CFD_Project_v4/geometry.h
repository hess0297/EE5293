/*
    File:     geometry.h
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  Functions that read a geometry file and set up the starting
              flow on the CPU before it is copied to the GPU.
*/

#ifndef GEOMETRY_H
#define GEOMETRY_H

#include <string>
#include "cfdData.h"
using namespace std;

/*
    loadGeometry: reads a geometry text file into a Flow.
    Precondition:  filename is a file whose first line is "nx ny",
                   followed by ny rows of nx cell numbers (0 to 4)
    Postcondition: returns a Flow with every cell type filled in and
                   u, v, p set to zero
*/
Flow loadGeometry(const string& filename);

/*
    applyBoundaries: sets the wall, inlet, outlet and far-field values.
    Precondition:  flow was made by loadGeometry
    Postcondition: boundary cells hold their starting values
*/
void applyBoundaries(Flow& flow, const Settings& settings);

/*
    initializeFlow: makes the starting guess for the whole grid.
    Precondition:  flow was made by loadGeometry
    Postcondition: v = 0, p = 0; u = initialSpeed (airfoil) or a
                   parabola in the main pipe and 0 elsewhere (water),
                   then the boundary values are applied
*/
void initializeFlow(Flow& flow, const Settings& settings);

#endif
