/*
    File:     gpuSetup.cpp
    Author:   Tim Hess
    Class:    EE 5239 - Final Project
    Date:     12/21/2026

    Purpose:  Gpu member functions that set things up: find the GPU,
              compile the seven kernel files, make the GPU arrays,
              copy the flow to and from the GPU, and set the kernel
              arguments.
*/

#include <iostream>
#include <fstream>
#include <string>
#include "Gpu.h"
using namespace std;

#ifdef _MSC_VER
#pragma comment(lib, "OpenCL.lib")
#endif

const int KERNEL_FILE_COUNT = 7;

// ------------------------------------------------------------------
//  Small helper functions
// ------------------------------------------------------------------

/*
    check: stops the program if an OpenCL call failed.
    Precondition:  error is the value an OpenCL function returned
    Postcondition: nothing happens if error is CL_SUCCESS
*/
void Gpu::check(cl_int error, const string& task){
    if(error != CL_SUCCESS){
        stopWithError(task + " (OpenCL error " + to_string(error) + ")");
    }
}

/*
    makeBuffer: makes an array of the given size in GPU memory.
    Postcondition: returns the new GPU array
*/
cl_mem Gpu::makeBuffer(size_t bytes){
    cl_int error = CL_SUCCESS;
    cl_mem buffer;

    buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, NULL,
                            &error);
    check(error, "Allocate GPU memory");
    return buffer;
}

/*
    copyToGpu / copyFromGpu / copyOnGpu: move data around.
    CL_TRUE means "wait until the copy is finished".
*/
void Gpu::copyToGpu(cl_mem buffer, size_t bytes, const void* data,
                    const string& task){
    check(clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes, data,
                               0, NULL, NULL), task);
}

void Gpu::copyFromGpu(cl_mem buffer, size_t bytes, void* data,
                      const string& task){
    check(clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, bytes, data,
                              0, NULL, NULL), task);
}

void Gpu::copyOnGpu(cl_mem from, cl_mem to, size_t bytes,
                    const string& task){
    check(clEnqueueCopyBuffer(queue, from, to, 0, 0, bytes,
                              0, NULL, NULL), task);
}

/*
    makeKernel: gets one kernel out of the compiled program.
    Precondition:  start() already compiled the program
    Postcondition: returns the kernel called kernelName
*/
cl_kernel Gpu::makeKernel(const string& kernelName){
    cl_int error = CL_SUCCESS;
    cl_kernel kernel;

    kernel = clCreateKernel(program, kernelName.c_str(), &error);
    check(error, "Create kernel " + kernelName);
    return kernel;
}

/*
    releaseBuffer / releaseKernel: free one GPU object.
    The object is passed by reference so it can be set back to NULL.
*/
void Gpu::releaseBuffer(cl_mem& buffer){
    if(buffer != NULL){
        clReleaseMemObject(buffer);
        buffer = NULL;
    }
}

void Gpu::releaseKernel(cl_kernel& kernel){
    if(kernel != NULL){
        clReleaseKernel(kernel);
        kernel = NULL;
    }
}

// Frees every GPU array. Called before each new simulation.
void Gpu::releaseBuffers(){
    releaseBuffer(cell);
    releaseBuffer(u);
    releaseBuffer(v);
    releaseBuffer(p);
    releaseBuffer(oldU);
    releaseBuffer(oldV);
    releaseBuffer(trialU);
    releaseBuffer(trialV);
    releaseBuffer(trialP);
    releaseBuffer(lossValues);
    releaseBuffer(gradientValues);
    releaseBuffer(direction);
    releaseBuffer(oldDirection);
    releaseBuffer(oldGradient);
    releaseBuffer(sumsA);
    releaseBuffer(sumsB);
}

/*
    setBufferArg / setIntArg / setDoubleArg: give a kernel one argument.
    number is the position of the argument in the kernel, starting at 0.
*/
void Gpu::setBufferArg(cl_kernel kernel, int number, cl_mem buffer){
    check(clSetKernelArg(kernel, number, sizeof(cl_mem), &buffer),
          "Set GPU buffer argument");
}

void Gpu::setIntArg(cl_kernel kernel, int number, int value){
    check(clSetKernelArg(kernel, number, sizeof(int), &value),
          "Set GPU integer argument");
}

void Gpu::setDoubleArg(cl_kernel kernel, int number, double value){
    check(clSetKernelArg(kernel, number, sizeof(double), &value),
          "Set GPU double argument");
}

/*
    runKernel: runs a kernel with workItems copies running in parallel.
    Each copy gets its own number from get_global_id(0) in the .cl file.
*/
void Gpu::runKernel(cl_kernel kernel, int workItems){
    size_t work = workItems;

    check(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &work, NULL,
                                 0, NULL, NULL), "Run GPU kernel");
}

// ------------------------------------------------------------------
//  Start and stop
// ------------------------------------------------------------------

// The constructor sets every OpenCL object to NULL ("nothing yet").
Gpu::Gpu(){
    device = NULL;
    context = NULL;
    queue = NULL;
    program = NULL;

    lossKernel = NULL;
    gradientKernel = NULL;
    directionKernel = NULL;
    trialKernel = NULL;
    sumKernel = NULL;
    dotKernel = NULL;
    coordinateKernel = NULL;
    boundaryKernel = NULL;

    cell = NULL;
    u = NULL;
    v = NULL;
    p = NULL;
    oldU = NULL;
    oldV = NULL;
    trialU = NULL;
    trialV = NULL;
    trialP = NULL;
    lossValues = NULL;
    gradientValues = NULL;
    direction = NULL;
    oldDirection = NULL;
    oldGradient = NULL;
    sumsA = NULL;
    sumsB = NULL;

    nx = 0;
    ny = 0;
    count = 0;
    variables = 0;
    fluidCells = 0;
    currentSpeed = 0;
}

// The destructor frees everything on the GPU when the program ends.
Gpu::~Gpu(){
    releaseBuffers();

    releaseKernel(lossKernel);
    releaseKernel(gradientKernel);
    releaseKernel(directionKernel);
    releaseKernel(trialKernel);
    releaseKernel(sumKernel);
    releaseKernel(dotKernel);
    releaseKernel(coordinateKernel);
    releaseKernel(boundaryKernel);

    if(program != NULL){
        clReleaseProgram(program);
    }
    if(queue != NULL){
        clReleaseCommandQueue(queue);
    }
    if(context != NULL){
        clReleaseContext(context);
    }
}

/*
    findDevice: looks at every device of one type on every platform and
    keeps the one with the most memory.
    Precondition:  platforms holds platformCount OpenCL platforms;
                   type is CL_DEVICE_TYPE_GPU or CL_DEVICE_TYPE_ALL
    Postcondition: device is the device with the most memory, or stays
                   NULL if there is no device of this type
*/
void Gpu::findDevice(cl_platform_id* platforms, int platformCount,
                     cl_device_type type){
    cl_uint deviceCount;
    cl_device_id* devices;
    cl_ulong memory;
    cl_ulong mostMemory = 0;
    cl_int error;
    char name[256] = "";

    for(int pl = 0; pl < platformCount; pl++){
        deviceCount = 0;
        error = clGetDeviceIDs(platforms[pl], type, 0, NULL, &deviceCount);

        // Skip a platform that has no device of this type.
        if(error == CL_SUCCESS && deviceCount > 0){
            devices = new cl_device_id[deviceCount];
            check(clGetDeviceIDs(platforms[pl], type, deviceCount,
                                 devices, NULL), "List devices");

            for(int d = 0; d < (int)deviceCount; d++){
                memory = 0;
                clGetDeviceInfo(devices[d], CL_DEVICE_NAME, sizeof(name),
                                name, NULL);
                clGetDeviceInfo(devices[d], CL_DEVICE_GLOBAL_MEM_SIZE,
                                sizeof(memory), &memory, NULL);
                cout << "Available device: " << name << endl;

                if(device == NULL || memory > mostMemory){
                    device = devices[d];
                    mostMemory = memory;
                }
            }
            delete [] devices;
        }
    }
}

/*
    start: picks the GPU with the most memory and compiles the kernels.
    Precondition:  the program is run from the project folder, so that
                   the kernels folder can be found
    Postcondition: all eight kernels are ready to run
*/
void Gpu::start(){
    cl_uint platformCount = 0;
    cl_platform_id* platforms;
    cl_device_fp_config doubleSupport = 0;
    cl_int error = CL_SUCCESS;
    char name[256] = "";
    string files[KERNEL_FILE_COUNT] = {
        "kernels/physics.cl",          // must be first: has cellLoss()
        "kernels/residuals.cl",
        "kernels/gradients.cl",
        "kernels/vectors.cl",
        "kernels/reductions.cl",
        "kernels/coordinates.cl",
        "kernels/boundaries.cl"
    };
    string source;
    string line;
    ifstream infile;
    const char* sourceText;
    size_t sourceLength;
    size_t logLength = 0;
    char* buildLog;

    // Step 1: list every OpenCL platform (AMD, NVIDIA, Intel, ...).
    check(clGetPlatformIDs(0, NULL, &platformCount),
          "Find OpenCL platforms");
    if(platformCount == 0){
        stopWithError("No OpenCL platforms found");
    }
    platforms = new cl_platform_id[platformCount];
    check(clGetPlatformIDs(platformCount, platforms, NULL),
          "List OpenCL platforms");

    // Step 2: look at every GPU and keep the one with the most memory.
    // If there is no GPU, look at every OpenCL device instead (for
    // example a CPU OpenCL driver). That is much slower, but it lets the
    // program be tested on a computer without a GPU.
    findDevice(platforms, platformCount, CL_DEVICE_TYPE_GPU);
    if(device == NULL){
        cout << "No OpenCL GPU found. Looking for any OpenCL device."
             << endl;
        findDevice(platforms, platformCount, CL_DEVICE_TYPE_ALL);
    }
    delete [] platforms;

    if(device == NULL){
        stopWithError("No OpenCL device found");
    }
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL);
    cout << "Selected device: " << name << endl;

    // The kernels use double, so the GPU must support it.
    clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG,
                    sizeof(doubleSupport), &doubleSupport, NULL);
    if(doubleSupport == 0){
        stopWithError("GPU does not support double precision");
    }

    // Step 3: a context and a queue. Work is sent to the GPU in the queue.
    context = clCreateContext(NULL, 1, &device, NULL, NULL, &error);
    check(error, "Create GPU context");
    queue = clCreateCommandQueue(context, device, 0, &error);
    check(error, "Create GPU queue");

    // Step 4: read all seven .cl files into one string.
    for(int f = 0; f < KERNEL_FILE_COUNT; f++){
        infile.open(files[f]);
        if(!infile){
            stopWithError("Cannot open " + files[f]
                          + ". Run from the project directory.");
        }
        while(getline(infile, line)){
            source += line + "\n";
        }
        source += "\n";
        infile.close();
        infile.clear();
        cout << "Loaded " << files[f] << endl;
    }

    // Step 5: compile the kernel code for this GPU.
    sourceText = source.c_str();
    sourceLength = source.size();
    program = clCreateProgramWithSource(context, 1, &sourceText,
                                        &sourceLength, &error);
    check(error, "Create OpenCL program");

    error = clBuildProgram(program, 1, &device, NULL, NULL, NULL);
    if(error != CL_SUCCESS){
        // Print the compiler's message so the .cl mistake can be found.
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0,
                              NULL, &logLength);
        buildLog = new char[logLength + 1];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG,
                              logLength, buildLog, NULL);
        buildLog[logLength] = '\0';
        cerr << "OpenCL compiler error:\n" << buildLog << endl;
        delete [] buildLog;
        check(error, "Compile OpenCL kernels");
    }

    // Step 6: get each kernel by its name in the .cl files.
    lossKernel = makeKernel("residualLoss");
    gradientKernel = makeKernel("residualGradient");
    directionKernel = makeKernel("makeDirection");
    trialKernel = makeKernel("trialFlow");
    sumKernel = makeKernel("sumBlocks");
    dotKernel = makeKernel("dotBlocks");
    coordinateKernel = makeKernel("coordinateSweep");
    boundaryKernel = makeKernel("updateBoundaries");

    cout << "All 7 OpenCL files compiled successfully." << endl;
}

// ------------------------------------------------------------------
//  One simulation
// ------------------------------------------------------------------

/*
    loadFlow: gets the GPU ready for a new simulation.
    Precondition:  start() was called; flow is the starting flow
    Postcondition: the GPU arrays hold the starting flow, and every
                   kernel argument that stays the same is set
*/
void Gpu::loadFlow(const Flow& flow, const Settings& newSettings){
    size_t cellBytes;
    size_t variableBytes;
    int groups;
    int external;
    double pressureScale;
    double* zeros;

    releaseBuffers();             // free the arrays of the last simulation

    nx = flow.nx;
    ny = flow.ny;
    count = nx * ny;
    variables = 3 * count;
    fluidCells = flow.fluidCells;
    settings = newSettings;
    currentSpeed = settings.initialSpeed;

    cellBytes = count * sizeof(double);
    variableBytes = variables * sizeof(double);
    groups = (variables + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Pressure is scaled so it is about the same size as the velocities.
    pressureScale = settings.density * settings.dx * settings.inletSpeed
                    / settings.dt;

    // Step 1: make the GPU arrays (once per simulation, not per step).
    cell = makeBuffer(count * sizeof(int));
    u = makeBuffer(cellBytes);
    v = makeBuffer(cellBytes);
    p = makeBuffer(cellBytes);
    oldU = makeBuffer(cellBytes);
    oldV = makeBuffer(cellBytes);
    trialU = makeBuffer(cellBytes);
    trialV = makeBuffer(cellBytes);
    trialP = makeBuffer(cellBytes);
    lossValues = makeBuffer(cellBytes);
    gradientValues = makeBuffer(variableBytes);
    direction = makeBuffer(variableBytes);
    oldDirection = makeBuffer(variableBytes);
    oldGradient = makeBuffer(variableBytes);
    sumsA = makeBuffer(groups * sizeof(double));
    sumsB = makeBuffer(groups * sizeof(double));

    // Step 2: copy the starting flow from the CPU to the GPU.
    copyToGpu(cell, count * sizeof(int), &flow.cell[0], "Upload geometry");
    copyToGpu(u, cellBytes, &flow.u[0], "Upload velocity u");
    copyToGpu(v, cellBytes, &flow.v[0], "Upload velocity v");
    copyToGpu(p, cellBytes, &flow.p[0], "Upload pressure");

    // The first conjugate gradient step has no old direction yet.
    zeros = new double[variables];
    for(int k = 0; k < variables; k++){
        zeros[k] = 0.0;
    }
    copyToGpu(oldDirection, variableBytes, zeros,
              "Initialize search direction");
    copyToGpu(oldGradient, variableBytes, zeros,
              "Initialize old gradient");
    delete [] zeros;

    // Step 3: set the kernel arguments that stay the same.
    // The argument numbers match the order in each kernel's .cl file.

    // residualLoss(u, v, p, oldU, oldV, cells, loss, nx, ny, dx, dt,
    //              density, viscosity, speed, weight)
    // Arguments 0, 1, 2 are set in lossOf() (current or trial flow).
    setBufferArg(lossKernel, 3, oldU);
    setBufferArg(lossKernel, 4, oldV);
    setBufferArg(lossKernel, 5, cell);
    setBufferArg(lossKernel, 6, lossValues);
    setIntArg(lossKernel, 7, nx);
    setIntArg(lossKernel, 8, ny);
    setDoubleArg(lossKernel, 9, settings.dx);
    setDoubleArg(lossKernel, 10, settings.dt);
    setDoubleArg(lossKernel, 11, settings.density);
    setDoubleArg(lossKernel, 12, settings.viscosity);
    setDoubleArg(lossKernel, 13, settings.inletSpeed);
    setDoubleArg(lossKernel, 14, settings.continuityWeight);

    // residualGradient(u, v, p, oldU, oldV, cells, gradient, nx, ny, dx,
    //                  dt, density, viscosity, speed, weight, pressureScale)
    setBufferArg(gradientKernel, 0, u);
    setBufferArg(gradientKernel, 1, v);
    setBufferArg(gradientKernel, 2, p);
    setBufferArg(gradientKernel, 3, oldU);
    setBufferArg(gradientKernel, 4, oldV);
    setBufferArg(gradientKernel, 5, cell);
    setBufferArg(gradientKernel, 6, gradientValues);
    setIntArg(gradientKernel, 7, nx);
    setIntArg(gradientKernel, 8, ny);
    setDoubleArg(gradientKernel, 9, settings.dx);
    setDoubleArg(gradientKernel, 10, settings.dt);
    setDoubleArg(gradientKernel, 11, settings.density);
    setDoubleArg(gradientKernel, 12, settings.viscosity);
    setDoubleArg(gradientKernel, 13, settings.inletSpeed);
    setDoubleArg(gradientKernel, 14, settings.continuityWeight);
    setDoubleArg(gradientKernel, 15, pressureScale);

    // makeDirection(gradient, oldDirection, direction, count, beta)
    // Argument 4 (beta) is set in makeDirection().
    setBufferArg(directionKernel, 0, gradientValues);
    setBufferArg(directionKernel, 1, oldDirection);
    setBufferArg(directionKernel, 2, direction);
    setIntArg(directionKernel, 3, variables);

    // trialFlow(u, v, p, trialU, trialV, trialP, cell, direction, count,
    //           velocityScale, pressureScale, step)
    // Argument 11 (step) is set in makeTrial().
    setBufferArg(trialKernel, 0, u);
    setBufferArg(trialKernel, 1, v);
    setBufferArg(trialKernel, 2, p);
    setBufferArg(trialKernel, 3, trialU);
    setBufferArg(trialKernel, 4, trialV);
    setBufferArg(trialKernel, 5, trialP);
    setBufferArg(trialKernel, 6, cell);
    setBufferArg(trialKernel, 7, direction);
    setIntArg(trialKernel, 8, count);
    setDoubleArg(trialKernel, 9, settings.inletSpeed);
    setDoubleArg(trialKernel, 10, pressureScale);

    // coordinateSweep(u, v, p, oldU, oldV, cells, nx, ny, dx, dt, density,
    //                 viscosity, speed, weight, pressureScale,
    //                 learningRate, color, maxLineSearch)
    // Argument 16 (color) is set in coordinateSweep().
    setBufferArg(coordinateKernel, 0, u);
    setBufferArg(coordinateKernel, 1, v);
    setBufferArg(coordinateKernel, 2, p);
    setBufferArg(coordinateKernel, 3, oldU);
    setBufferArg(coordinateKernel, 4, oldV);
    setBufferArg(coordinateKernel, 5, cell);
    setIntArg(coordinateKernel, 6, nx);
    setIntArg(coordinateKernel, 7, ny);
    setDoubleArg(coordinateKernel, 8, settings.dx);
    setDoubleArg(coordinateKernel, 9, settings.dt);
    setDoubleArg(coordinateKernel, 10, settings.density);
    setDoubleArg(coordinateKernel, 11, settings.viscosity);
    setDoubleArg(coordinateKernel, 12, settings.inletSpeed);
    setDoubleArg(coordinateKernel, 13, settings.continuityWeight);
    setDoubleArg(coordinateKernel, 14, pressureScale);
    setDoubleArg(coordinateKernel, 15, settings.learningRate);
    setIntArg(coordinateKernel, 17, settings.maxLineSearch);

    // updateBoundaries(u, v, p, cells, nx, ny, speed, external)
    // Argument 6 (speed) is set in setBoundarySpeed().
    if(settings.externalFlow){
        external = 1;
    }
    else{
        external = 0;
    }
    setBufferArg(boundaryKernel, 0, u);
    setBufferArg(boundaryKernel, 1, v);
    setBufferArg(boundaryKernel, 2, p);
    setBufferArg(boundaryKernel, 3, cell);
    setIntArg(boundaryKernel, 4, nx);
    setIntArg(boundaryKernel, 5, ny);
    setIntArg(boundaryKernel, 7, external);
}

/*
    beginTimeStep: saves the current velocity as the "old" velocity.
    The copy happens inside GPU memory, so the CPU is not used.
*/
void Gpu::beginTimeStep(){
    size_t bytes = count * sizeof(double);

    copyOnGpu(u, oldU, bytes, "Save previous u");
    copyOnGpu(v, oldV, bytes, "Save previous v");
}

/*
    setBoundarySpeed: updates the inlet and far-field speed on the GPU.
    Postcondition: boundary cells match the new speed
*/
void Gpu::setBoundarySpeed(double speed){
    currentSpeed = speed;
    setDoubleArg(boundaryKernel, 6, speed);
    runKernel(boundaryKernel, count);
}

// Refreshes the outlet values at the end of a time step.
void Gpu::finishTimeStep(){
    setBoundarySpeed(currentSpeed);
}

/*
    downloadFlow: copies the flow from the GPU back to the CPU.
    Precondition:  flow is the same size as the one given to loadFlow
    Postcondition: flow.u, flow.v and flow.p hold the GPU values
*/
void Gpu::downloadFlow(Flow& flow){
    size_t bytes = count * sizeof(double);

    copyFromGpu(u, bytes, &flow.u[0], "Download u");
    copyFromGpu(v, bytes, &flow.v[0], "Download v");
    copyFromGpu(p, bytes, &flow.p[0], "Download pressure");
}
