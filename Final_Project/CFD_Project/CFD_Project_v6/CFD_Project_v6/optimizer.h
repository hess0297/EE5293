//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - optimizer.h
//
// Purpose: The function that solves one time step.
//****************************************************************************
#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include "cfdData.h"
#include "Gpu.h"

Result optimize(Gpu &gpu, const Settings &settings, int method,
                double residuals[], double seconds[]);

#endif
