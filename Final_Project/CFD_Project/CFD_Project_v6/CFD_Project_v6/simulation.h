//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - simulation.h
//
// Purpose: The function that runs one complete simulation.
//****************************************************************************
#ifndef SIMULATION_H
#define SIMULATION_H

#include "cfdData.h"
#include "Gpu.h"

bool runSimulation(Gpu &gpu, const Settings &settings, const RunInfo &run,
                   int method, bool isFirst);

#endif
