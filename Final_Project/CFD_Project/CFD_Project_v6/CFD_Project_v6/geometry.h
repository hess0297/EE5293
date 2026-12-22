//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - geometry.h
//
// Purpose: Functions that read a geometry file and set up the starting flow.
//****************************************************************************
#ifndef GEOMETRY_H
#define GEOMETRY_H

#include <string>
#include "cfdData.h"
#include "Flow.h"
using namespace std;

void loadGeometry(const string &filename, Flow &flow);
void initializeFlow(Flow &flow, const Settings &settings);

#endif
