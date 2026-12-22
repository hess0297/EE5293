/*
    File:     Gpu.h
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  The Gpu class. It owns everything on the graphics card:
              the OpenCL setup, the compiled kernels from the kernels
              folder, and the GPU arrays (buffers) that hold the flow.

              The flow stays on the GPU the whole time. The CPU only gets
              back single numbers (a loss or a dot product), so very little
              data has to travel between the CPU and the GPU.

              The member functions are written in two files:
                  gpuSetup.cpp - start the GPU, make buffers, set arguments
                  gpuMath.cpp  - the math steps the optimizer calls
*/

#ifndef GPU_H
#define GPU_H

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <string>
#include "cfdData.h"
using namespace std;

// The reduction kernels add numbers in groups of 128.
// This must match the 128 in kernels/reductions.cl.
const int BLOCK_SIZE = 128;

class Gpu{

    public:
        // Never copy a Gpu object (pass it by reference, Gpu& gpu).
        // A copy would free the same GPU memory twice.
        Gpu();
        ~Gpu();

        // ----- gpuSetup.cpp -----
        void start();
        void loadFlow(const Flow& flow, const Settings& newSettings);
        void beginTimeStep();
        void setBoundarySpeed(double speed);
        void finishTimeStep();
        void downloadFlow(Flow& flow);

        // ----- gpuMath.cpp -----
        double loss();
        double trialLoss();
        double gradient();
        void makeDirection(double beta);
        double directionSlope();
        void makeTrial(double step);
        void acceptTrial();
        void rememberDirection();
        void rememberGradient();
        double gradientOverlap();
        void coordinateSweep(double step);

        int getFluidCells() const {return fluidCells;}

    private:
        // OpenCL objects
        cl_device_id device;
        cl_context context;
        cl_command_queue queue;
        cl_program program;

        // Kernels (the function name inside the .cl file is in quotes)
        cl_kernel lossKernel;                  // "residualLoss"
        cl_kernel gradientKernel;              // "residualGradient"
        cl_kernel directionKernel;             // "makeDirection"
        cl_kernel trialKernel;                 // "trialFlow"
        cl_kernel sumKernel;                   // "sumBlocks"
        cl_kernel dotKernel;                   // "dotBlocks"
        cl_kernel coordinateKernel;            // "coordinateSweep"
        cl_kernel boundaryKernel;              // "updateBoundaries"

        // GPU arrays (buffers)
        cl_mem cell;                           // cell types
        cl_mem u;                              // current flow
        cl_mem v;
        cl_mem p;
        cl_mem oldU;                           // flow at the last time step
        cl_mem oldV;
        cl_mem trialU;                         // a flow the optimizer tries
        cl_mem trialV;
        cl_mem trialP;
        cl_mem lossValues;                     // loss of each cell
        cl_mem gradientValues;                 // 3 values per cell (u, v, p)
        cl_mem direction;                      // search direction
        cl_mem oldDirection;                   // last search direction
        cl_mem oldGradient;                    // last gradient (for CG beta)
        cl_mem sumsA;                          // scratch space for adding
        cl_mem sumsB;

        // Sizes
        int nx;
        int ny;
        int count;                         // nx * ny cells
        int variables;                     // 3 * count (u, v and p)
        int fluidCells;

        Settings settings;
        double currentSpeed;

        // Helper functions (gpuSetup.cpp)
        void check(cl_int error, const string& task);
        cl_mem makeBuffer(size_t bytes);
        void copyToGpu(cl_mem buffer, size_t bytes, const void* data,
                       const string& task);
        void copyFromGpu(cl_mem buffer, size_t bytes, void* data,
                         const string& task);
        void copyOnGpu(cl_mem from, cl_mem to, size_t bytes,
                       const string& task);
        cl_kernel makeKernel(const string& kernelName);
        void releaseBuffer(cl_mem& buffer);
        void releaseKernel(cl_kernel& kernel);
        void releaseBuffers();
        void setBufferArg(cl_kernel kernel, int number, cl_mem buffer);
        void setIntArg(cl_kernel kernel, int number, int value);
        void setDoubleArg(cl_kernel kernel, int number, double value);
        void runKernel(cl_kernel kernel, int workItems);
        void findDevice(cl_platform_id* platforms, int platformCount,
                        cl_device_type type);

        // Helper functions (gpuMath.cpp)
        double addUp(cl_mem numbers, int howMany);
        double dot(cl_mem a, cl_mem b);
        double lossOf(cl_mem flowU, cl_mem flowV, cl_mem flowP);
};

#endif
