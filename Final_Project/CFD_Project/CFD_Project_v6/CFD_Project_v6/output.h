//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - output.h
//
// Purpose: Functions that measure the flow and save the CSV files.
//****************************************************************************
#ifndef OUTPUT_H
#define OUTPUT_H

#include <string>
#include "cfdData.h"
#include "Flow.h"
using namespace std;

double findInletFlow(const Flow &flow, double dx);
void findOutletFlows(const Flow &flow, double dx, double &right, double &top,
                     double &other);
double findInletPressure(const Flow &flow);
double findFrontPressure(const Flow &flow);

void saveFlow(const string &filename, const Flow &flow, double dx);
void saveHistory(const string &filename, const Result history[], int steps,
                 double dt);
void addSummary(const string &filename, bool isFirst, const RunInfo &run,
                const Settings &settings, const Flow &flow,
                const Result history[], double seconds);
int countStops(const Result history[], int steps, int reason);

#endif
