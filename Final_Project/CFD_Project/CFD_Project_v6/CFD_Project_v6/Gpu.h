//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - Gpu.h
//
// Purpose: The Gpu class. It owns everything on the graphics card: the
//          OpenCL setup, the kernels (functions that run on the GPU) and the
//          buffers (arrays in GPU memory).
//
//          The methods are in three files:
//              gpuSetup.cpp    - starts the GPU and moves data
//              gpuMath.cpp     - does the math for the optimizer
//              gpuPressure.cpp - makes the starting guess of a time step
//****************************************************************************
#ifndef GPU_H
#define GPU_H

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <string>
#include "cfdData.h"
#include "Flow.h"
using namespace std;

// How many numbers a reduction kernel adds. This must match reductions.cl.
const int BLOCK_SIZE = 128;

// Coordinate descent updates cells together if they are 5 cells apart. This
// must match GROUP_SPACING in coordinates.cl.
const int GROUP_SPACING = 5;

// Each cell has three values: u, v and p.
const int VALUES_PER_CELL = 3;

// Never copy a Gpu. Always pass it by reference (Gpu &gpu), because two
// copies would release the same GPU memory twice.
class Gpu{
    public:
        Gpu();
        ~Gpu();

        // Methods in gpuSetup.cpp
        void start();
        void loadFlow(const Flow &flow, const Settings &settings);
        void beginTimeStep();
        void setBoundarySpeed(double speed);
        void finishTimeStep();
        void downloadFlow(Flow &flow);
        int getFluidCells() const {return fluidCells;}

        // Methods in gpuMath.cpp
        double findLoss();
        double findTrialLoss();
        double findGradient();
        double findDirectionSlope();
        double findGradientOverlap();
        void makeDirection(double beta);
        void makeTrial(double step);
        void acceptTrial();
        void saveDirection();
        void saveGradient();
        void sweepCoordinates(double step);

        // Methods in gpuPressure.cpp
        void makeStartingGuess(double tolerance);

    private:
        // OpenCL objects
        cl_device_id device;
        cl_context context;
        cl_command_queue queue;
        cl_program program;

        // Kernels
        cl_kernel lossKernel;
        cl_kernel gradientKernel;
        cl_kernel directionKernel;
        cl_kernel trialKernel;
        cl_kernel sumKernel;
        cl_kernel multiplyKernel;
        cl_kernel coordinateKernel;
        cl_kernel boundaryKernel;

        // Kernels for the starting guess
        cl_kernel predictKernel;
        cl_kernel pressureGradientKernel;
        cl_kernel matrixKernel;
        cl_kernel addKernel;
        cl_kernel pressureDirectionKernel;
        cl_kernel inletKernel;
        cl_kernel correctKernel;

        // Buffers with one value for each cell
        cl_mem cells;               // cell types
        cl_mem u;                   // current flow
        cl_mem v;
        cl_mem p;
        cl_mem oldU;                // flow at the last time step
        cl_mem oldV;
        cl_mem trialU;              // flow that the optimizer is trying
        cl_mem trialV;
        cl_mem trialP;
        cl_mem lossValues;
        cl_mem pressureGradient;    // for the starting guess
        cl_mem pressureDirection;
        cl_mem matrixProduct;       // the matrix A * pressureDirection

        // Buffers with three values for each cell
        cl_mem gradient;
        cl_mem oldGradient;
        cl_mem direction;
        cl_mem oldDirection;

        // Buffers for adding long arrays
        cl_mem sumsA;
        cl_mem sumsB;

        int nx;
        int ny;
        int count;                  // number of cells
        int valueCount;             // 3 * count
        int fluidCells;
        double currentSpeed;        // inlet speed now, m/s
        double pressureScale;       // normal size of a pressure, Pa

        // Helpers in gpuSetup.cpp
        void check(cl_int error, const string &task);
        void findDevice(cl_device_type type);
        void searchPlatform(cl_platform_id platform, cl_device_type type,
                            cl_ulong &mostMemory);
        void selectDevice();
        void checkDoubleSupport();
        void makeQueue();
        string readKernelFiles();
        void buildProgram(const string &source);
        void printBuildLog();
        cl_kernel makeKernel(const string &name);
        void makeKernels();
        void releaseKernel(cl_kernel &kernel);
        cl_mem makeBuffer(size_t bytes);
        void makeBuffers();
        void releaseBuffer(cl_mem &buffer);
        void releaseBuffers();
        void copyToGpu(cl_mem buffer, size_t bytes, const void *data);
        void copyFromGpu(cl_mem buffer, size_t bytes, void *data);
        void copyOnGpu(cl_mem from, cl_mem to, size_t bytes);
        void uploadFlow(const Flow &flow);
        void clearBuffer(cl_mem buffer, int size);
        void setBufferArg(cl_kernel kernel, int number, cl_mem buffer);
        void setIntArg(cl_kernel kernel, int number, int value);
        void setDoubleArg(cl_kernel kernel, int number, double value);
        void setFlowArgs(cl_kernel kernel, int number,
                         const Settings &settings);
        void setLossArgs(const Settings &settings);
        void setGradientArgs(const Settings &settings);
        void setDirectionArgs();
        void setTrialArgs(const Settings &settings);
        void setCoordinateArgs(const Settings &settings);
        void setBoundaryArgs(bool isAirfoil);
        void setVelocityArgs(const Settings &settings);
        void setPressureArgs(const Settings &settings);
        void runKernel(cl_kernel kernel, int copies);

        // Helpers in gpuMath.cpp
        int countBlocks(int size) const;
        double addUp(cl_mem numbers, int size);
        double findDotProduct(cl_mem a, cl_mem b, int size);
        double findFlowLoss(cl_mem flowU, cl_mem flowV, cl_mem flowP);

        // Helpers in gpuPressure.cpp
        void solvePressure(double tolerance);
        void addScaled(cl_mem target, cl_mem source, double amount);
};// end Gpu

#endif
