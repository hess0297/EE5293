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
        Gpu() {}
        ~Gpu();

        // A Gpu can not be copied, or the GPU memory would be freed twice.
        Gpu(const Gpu& other) = delete;
        Gpu& operator=(const Gpu& other) = delete;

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
        cl_device_id device = nullptr;
        cl_context context = nullptr;
        cl_command_queue queue = nullptr;
        cl_program program = nullptr;

        // Kernels (the function name inside the .cl file is in quotes)
        cl_kernel lossKernel = nullptr;        // "residualLoss"
        cl_kernel gradientKernel = nullptr;    // "residualGradient"
        cl_kernel directionKernel = nullptr;   // "makeDirection"
        cl_kernel trialKernel = nullptr;       // "trialFlow"
        cl_kernel sumKernel = nullptr;         // "sumBlocks"
        cl_kernel dotKernel = nullptr;         // "dotBlocks"
        cl_kernel coordinateKernel = nullptr;  // "coordinateSweep"
        cl_kernel boundaryKernel = nullptr;    // "updateBoundaries"

        // GPU arrays (buffers)
        cl_mem cell = nullptr;                 // cell types
        cl_mem u = nullptr;                    // current flow
        cl_mem v = nullptr;
        cl_mem p = nullptr;
        cl_mem oldU = nullptr;                 // flow at the last time step
        cl_mem oldV = nullptr;
        cl_mem trialU = nullptr;               // a flow the optimizer tries
        cl_mem trialV = nullptr;
        cl_mem trialP = nullptr;
        cl_mem lossValues = nullptr;           // loss of each cell
        cl_mem gradientValues = nullptr;       // 3 values per cell (u, v, p)
        cl_mem direction = nullptr;            // search direction
        cl_mem oldDirection = nullptr;         // last search direction
        cl_mem oldGradient = nullptr;          // last gradient (for CG beta)
        cl_mem sumsA = nullptr;                // scratch space for adding
        cl_mem sumsB = nullptr;

        // Sizes
        int nx = 0;
        int ny = 0;
        int count = 0;                         // nx * ny cells
        int variables = 0;                     // 3 * count (u, v and p)
        int fluidCells = 0;

        Settings settings;
        double currentSpeed = 0;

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

        // Helper functions (gpuMath.cpp)
        double addUp(cl_mem numbers, int howMany);
        double dot(cl_mem a, cl_mem b);
        double lossOf(cl_mem flowU, cl_mem flowV, cl_mem flowP);
};

#endif
