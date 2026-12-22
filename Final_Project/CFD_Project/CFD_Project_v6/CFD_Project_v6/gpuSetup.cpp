//****************************************************************************
// Programmer: Tim Hess
// Date:       12/21/2026
// Class:      EE 5239
// Program:    Final Project - gpuSetup.cpp
//
// Purpose: The Gpu methods that find the GPU, compile the kernels, make the
//          buffers, move data and set the kernel arguments.
//****************************************************************************
#include <iostream>
#include <fstream>
#include <string>
#include "Gpu.h"
using namespace std;

#ifdef _MSC_VER
#pragma comment(lib, "OpenCL.lib")
#endif

const int NAME_LENGTH = 256;        // longest device name

// The kernel files are joined in this order. physics.cl must be first and
// gradients.cl must be before coordinates.cl, because the later files use
// functions from the earlier ones.
const int KERNEL_FILE_COUNT = 8;
const string KERNEL_FILES[KERNEL_FILE_COUNT] = {
    "kernels/physics.cl",
    "kernels/residuals.cl",
    "kernels/gradients.cl",
    "kernels/vectors.cl",
    "kernels/reductions.cl",
    "kernels/coordinates.cl",
    "kernels/boundaries.cl",
    "kernels/pressure.cl"
};

//****************************************************************************
// Purpose: Make a Gpu that is not started yet.
//
// Parameters: None
//
// Pre:  None
//
// Post: Every OpenCL object is nullptr and every number is 0.
//****************************************************************************
Gpu::Gpu(){
    device = nullptr;
    context = nullptr;
    queue = nullptr;
    program = nullptr;

    lossKernel = nullptr;
    gradientKernel = nullptr;
    directionKernel = nullptr;
    trialKernel = nullptr;
    sumKernel = nullptr;
    multiplyKernel = nullptr;
    coordinateKernel = nullptr;
    boundaryKernel = nullptr;
    predictKernel = nullptr;
    pressureGradientKernel = nullptr;
    matrixKernel = nullptr;
    addKernel = nullptr;
    pressureDirectionKernel = nullptr;
    inletKernel = nullptr;
    correctKernel = nullptr;

    cells = nullptr;
    u = nullptr;
    v = nullptr;
    p = nullptr;
    oldU = nullptr;
    oldV = nullptr;
    trialU = nullptr;
    trialV = nullptr;
    trialP = nullptr;
    lossValues = nullptr;
    pressureGradient = nullptr;
    pressureDirection = nullptr;
    matrixProduct = nullptr;
    gradient = nullptr;
    oldGradient = nullptr;
    direction = nullptr;
    oldDirection = nullptr;
    sumsA = nullptr;
    sumsB = nullptr;

    nx = 0;
    ny = 0;
    count = 0;
    valueCount = 0;
    fluidCells = 0;
    currentSpeed = 0.0;
    pressureScale = 0.0;
}// end constructor

//****************************************************************************
// Purpose: Release everything on the GPU.
//
// Parameters: None
//
// Pre:  None
//
// Post: The buffers, kernels and OpenCL objects are released.
//****************************************************************************
Gpu::~Gpu(){
    releaseBuffers();

    releaseKernel(lossKernel);
    releaseKernel(gradientKernel);
    releaseKernel(directionKernel);
    releaseKernel(trialKernel);
    releaseKernel(sumKernel);
    releaseKernel(multiplyKernel);
    releaseKernel(coordinateKernel);
    releaseKernel(boundaryKernel);
    releaseKernel(predictKernel);
    releaseKernel(pressureGradientKernel);
    releaseKernel(matrixKernel);
    releaseKernel(addKernel);
    releaseKernel(pressureDirectionKernel);
    releaseKernel(inletKernel);
    releaseKernel(correctKernel);

    if(program != nullptr){
        clReleaseProgram(program);
    }
    if(queue != nullptr){
        clReleaseCommandQueue(queue);
    }
    if(context != nullptr){
        clReleaseContext(context);
    }
}// end destructor

//****************************************************************************
// Purpose: Get the GPU ready to run kernels.
//
// Parameters: None
//
// Pre:  The program runs from the project folder, so it can find kernels/.
//
// Post: Every kernel is compiled. Ends the program if something failed.
//****************************************************************************
void Gpu::start(){
    selectDevice();
    checkDoubleSupport();
    makeQueue();
    buildProgram(readKernelFiles());
    makeKernels();
    cout << "All OpenCL files compiled successfully." << endl;
}// end start

//****************************************************************************
// Purpose: Check the error code that every OpenCL function gives back.
//
// Parameters: error - the error code
//             task  - what the program was doing, for the message
//
// Pre:  None
//
// Post: Ends the program if the code is not CL_SUCCESS.
//****************************************************************************
void Gpu::check(cl_int error, const string &task){
    if(error != CL_SUCCESS){
        stopWithError(task + " (OpenCL error " + to_string(error) + ")");
    }
}// end check

//****************************************************************************
// Purpose: Choose the device that runs the kernels.
//
// Parameters: None
//
// Pre:  None
//
// Post: device is the GPU with the most memory. If there is no GPU, it is
//       any other OpenCL device. Ends the program if there is none.
//****************************************************************************
void Gpu::selectDevice(){
    char name[NAME_LENGTH] = "";    // OpenCL needs a char array

    findDevice(CL_DEVICE_TYPE_GPU);
    if(device == nullptr){
        cout << "No GPU found. Looking for any OpenCL device." << endl;
        findDevice(CL_DEVICE_TYPE_ALL);
    }
    if(device == nullptr){
        stopWithError("No OpenCL device found");
    }

    check(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name,
                          nullptr), "Read device name");
    cout << "Selected device: " << name << endl;
}// end selectDevice

//****************************************************************************
// Purpose: Search every OpenCL platform (AMD, NVIDIA, Intel) for the device
//          with the most memory.
//
// Parameters: type - CL_DEVICE_TYPE_GPU or CL_DEVICE_TYPE_ALL
//
// Pre:  None
//
// Post: device is set, or is still nullptr if no device was found.
//****************************************************************************
void Gpu::findDevice(cl_device_type type){
    cl_uint platformCount = 0;
    cl_platform_id *platforms = nullptr;
    cl_ulong mostMemory = 0;

    check(clGetPlatformIDs(0, nullptr, &platformCount),
          "Find OpenCL platforms");
    platforms = new cl_platform_id[platformCount];
    check(clGetPlatformIDs(platformCount, platforms, nullptr),
          "List OpenCL platforms");

    for(cl_uint k = 0; k < platformCount; k++){
        searchPlatform(platforms[k], type, mostMemory);
    }

    delete [] platforms;
}// end findDevice

//****************************************************************************
// Purpose: Search one OpenCL platform for a device with more memory.
//
// Parameters: platform   - the platform to search
//             type       - CL_DEVICE_TYPE_GPU or CL_DEVICE_TYPE_ALL
//             mostMemory - memory of the best device so far, in bytes
//
// Pre:  None
//
// Post: device and mostMemory are updated if a better device was found.
//****************************************************************************
void Gpu::searchPlatform(cl_platform_id platform, cl_device_type type,
                         cl_ulong &mostMemory){
    cl_uint deviceCount = 0;
    cl_device_id *devices = nullptr;
    cl_ulong memory = 0;
    cl_int error = clGetDeviceIDs(platform, type, 0, nullptr, &deviceCount);

    // An error here only means that this platform has no such device.
    if(error == CL_SUCCESS && deviceCount > 0){
        devices = new cl_device_id[deviceCount];
        check(clGetDeviceIDs(platform, type, deviceCount, devices, nullptr),
              "List devices");

        for(cl_uint k = 0; k < deviceCount; k++){
            check(clGetDeviceInfo(devices[k], CL_DEVICE_GLOBAL_MEM_SIZE,
                                  sizeof(memory), &memory, nullptr),
                  "Read device memory");
            if(device == nullptr || memory > mostMemory){
                device = devices[k];
                mostMemory = memory;
            }
        }

        delete [] devices;
    }
}// end searchPlatform

//****************************************************************************
// Purpose: Check that the device can use double, because the kernels do.
//
// Parameters: None
//
// Pre:  selectDevice was called.
//
// Post: Ends the program if the device can not use double.
//****************************************************************************
void Gpu::checkDoubleSupport(){
    cl_device_fp_config support = 0;

    clGetDeviceInfo(device, CL_DEVICE_DOUBLE_FP_CONFIG, sizeof(support),
                    &support, nullptr);
    if(support == 0){
        stopWithError("The GPU does not support double precision");
    }
}// end checkDoubleSupport

//****************************************************************************
// Purpose: Make the queue that sends work to the device.
//
// Parameters: None
//
// Pre:  selectDevice was called.
//
// Post: context and queue are set.
//****************************************************************************
void Gpu::makeQueue(){
    cl_int error = CL_SUCCESS;

    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &error);
    check(error, "Create GPU context");

    queue = clCreateCommandQueue(context, device, 0, &error);
    check(error, "Create GPU queue");
}// end makeQueue

//****************************************************************************
// Purpose: Read all of the kernel files.
//
// Parameters: None
//
// Pre:  The program runs from the project folder.
//
// Post: Returns the text of every file, joined together. Ends the program if
//       a file can not be opened.
//****************************************************************************
string Gpu::readKernelFiles(){
    ifstream infile;
    string source = "";
    string line = "";

    for(int k = 0; k < KERNEL_FILE_COUNT; k++){
        infile.open(KERNEL_FILES[k]);
        if(!infile){
            stopWithError("Cannot open " + KERNEL_FILES[k]
                          + ". Run from the project folder.");
        }
        while(getline(infile, line)){
            source += line + "\n";
        }
        infile.close();
        infile.clear();             // forget the end of the last file
    }

    return source;
}// end readKernelFiles

//****************************************************************************
// Purpose: Compile the kernels for the device.
//
// Parameters: source - the text of the kernel files
//
// Pre:  makeQueue was called.
//
// Post: program is set. If there is a mistake in a kernel file, prints the
//       compiler message and ends the program.
//****************************************************************************
void Gpu::buildProgram(const string &source){
    const char *text = source.c_str();
    size_t length = source.size();
    cl_int error = CL_SUCCESS;

    program = clCreateProgramWithSource(context, 1, &text, &length, &error);
    check(error, "Create OpenCL program");

    error = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if(error != CL_SUCCESS){
        printBuildLog();
    }
    check(error, "Compile OpenCL kernels");
}// end buildProgram

//****************************************************************************
// Purpose: Print the messages from the kernel compiler.
//
// Parameters: None
//
// Pre:  program is set.
//
// Post: The messages are printed.
//****************************************************************************
void Gpu::printBuildLog(){
    size_t length = 0;
    char *log = nullptr;            // OpenCL needs a char array

    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                          &length);
    log = new char[length + 1];
    clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, length, log,
                          nullptr);
    log[length] = '\0';

    cout << "OpenCL compiler messages:\n" << log << endl;
    delete [] log;
}// end printBuildLog

//****************************************************************************
// Purpose: Get one kernel from the compiled program.
//
// Parameters: name - the name of the kernel in the .cl file
//
// Pre:  buildProgram was called.
//
// Post: Returns the kernel.
//****************************************************************************
cl_kernel Gpu::makeKernel(const string &name){
    cl_int error = CL_SUCCESS;
    cl_kernel kernel = clCreateKernel(program, name.c_str(), &error);

    check(error, "Create kernel " + name);
    return kernel;
}// end makeKernel

//****************************************************************************
// Purpose: Get every kernel from the compiled program.
//
// Parameters: None
//
// Pre:  buildProgram was called.
//
// Post: Every kernel is set.
//****************************************************************************
void Gpu::makeKernels(){
    lossKernel = makeKernel("findLosses");
    gradientKernel = makeKernel("findGradient");
    directionKernel = makeKernel("makeDirection");
    trialKernel = makeKernel("makeTrial");
    sumKernel = makeKernel("sumBlocks");
    multiplyKernel = makeKernel("multiplyBlocks");
    coordinateKernel = makeKernel("sweepCoordinates");
    boundaryKernel = makeKernel("updateBoundaries");

    predictKernel = makeKernel("predictVelocity");
    pressureGradientKernel = makeKernel("findPressureGradient");
    matrixKernel = makeKernel("multiplyMatrix");
    addKernel = makeKernel("addScaled");
    pressureDirectionKernel = makeKernel("makeDirection");
    inletKernel = makeKernel("setInletPressure");
    correctKernel = makeKernel("correctVelocity");
}// end makeKernels

//****************************************************************************
// Purpose: Release one kernel.
//
// Parameters: kernel - the kernel to release
//
// Pre:  None
//
// Post: kernel is nullptr.
//****************************************************************************
void Gpu::releaseKernel(cl_kernel &kernel){
    if(kernel != nullptr){
        clReleaseKernel(kernel);
        kernel = nullptr;
    }
}// end releaseKernel

//****************************************************************************
// Purpose: Get the GPU ready for a new simulation.
//
// Parameters: flow     - the starting flow
//             settings - the simulation
//
// Pre:  start was called.
//
// Post: The starting flow is on the GPU and the kernel arguments are set.
//****************************************************************************
void Gpu::loadFlow(const Flow &flow, const Settings &settings){
    nx = flow.getNx();
    ny = flow.getNy();
    count = flow.getCount();
    valueCount = VALUES_PER_CELL * count;
    fluidCells = flow.countCells(FLUID);
    currentSpeed = settings.startSpeed;

    // The normal size of a pressure. Dividing by it makes the pressures
    // about as large as the velocities for the optimizer.
    pressureScale = settings.density * settings.dx * settings.endSpeed
                    / settings.dt;

    releaseBuffers();               // from the last simulation
    makeBuffers();
    uploadFlow(flow);
    clearBuffer(oldDirection, valueCount);
    clearBuffer(oldGradient, valueCount);
    clearBuffer(pressureDirection, count);

    setLossArgs(settings);
    setGradientArgs(settings);
    setDirectionArgs();
    setTrialArgs(settings);
    setCoordinateArgs(settings);
    setBoundaryArgs(settings.isAirfoil);
    setVelocityArgs(settings);
    setPressureArgs(settings);
}// end loadFlow

//****************************************************************************
// Purpose: Make one array in GPU memory.
//
// Parameters: bytes - size of the array in bytes
//
// Pre:  bytes > 0
//
// Post: Returns the buffer.
//****************************************************************************
cl_mem Gpu::makeBuffer(size_t bytes){
    cl_int error = CL_SUCCESS;
    cl_mem buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes,
                                   nullptr, &error);

    check(error, "Make GPU buffer");
    return buffer;
}// end makeBuffer

//****************************************************************************
// Purpose: Make every buffer that a simulation needs.
//
// Parameters: None
//
// Pre:  count and valueCount are set, and the old buffers were released.
//
// Post: Every buffer is set, but holds no values yet.
//****************************************************************************
void Gpu::makeBuffers(){
    size_t cellBytes = count * sizeof(double);
    size_t valueBytes = valueCount * sizeof(double);
    size_t sumBytes = countBlocks(valueCount) * sizeof(double);

    cells = makeBuffer(count * sizeof(int));
    u = makeBuffer(cellBytes);
    v = makeBuffer(cellBytes);
    p = makeBuffer(cellBytes);
    oldU = makeBuffer(cellBytes);
    oldV = makeBuffer(cellBytes);
    trialU = makeBuffer(cellBytes);
    trialV = makeBuffer(cellBytes);
    trialP = makeBuffer(cellBytes);
    lossValues = makeBuffer(cellBytes);
    pressureGradient = makeBuffer(cellBytes);
    pressureDirection = makeBuffer(cellBytes);
    matrixProduct = makeBuffer(cellBytes);

    gradient = makeBuffer(valueBytes);
    oldGradient = makeBuffer(valueBytes);
    direction = makeBuffer(valueBytes);
    oldDirection = makeBuffer(valueBytes);

    sumsA = makeBuffer(sumBytes);
    sumsB = makeBuffer(sumBytes);
}// end makeBuffers

//****************************************************************************
// Purpose: Release one buffer.
//
// Parameters: buffer - the buffer to release
//
// Pre:  None
//
// Post: buffer is nullptr.
//****************************************************************************
void Gpu::releaseBuffer(cl_mem &buffer){
    if(buffer != nullptr){
        clReleaseMemObject(buffer);
        buffer = nullptr;
    }
}// end releaseBuffer

//****************************************************************************
// Purpose: Release every buffer.
//
// Parameters: None
//
// Pre:  None
//
// Post: Every buffer is nullptr.
//****************************************************************************
void Gpu::releaseBuffers(){
    releaseBuffer(cells);
    releaseBuffer(u);
    releaseBuffer(v);
    releaseBuffer(p);
    releaseBuffer(oldU);
    releaseBuffer(oldV);
    releaseBuffer(trialU);
    releaseBuffer(trialV);
    releaseBuffer(trialP);
    releaseBuffer(lossValues);
    releaseBuffer(pressureGradient);
    releaseBuffer(pressureDirection);
    releaseBuffer(matrixProduct);
    releaseBuffer(gradient);
    releaseBuffer(oldGradient);
    releaseBuffer(direction);
    releaseBuffer(oldDirection);
    releaseBuffer(sumsA);
    releaseBuffer(sumsB);
}// end releaseBuffers

//****************************************************************************
// Purpose: Copy an array from the CPU to the GPU.
//
// Parameters: buffer - where to copy to
//             bytes  - how much to copy
//             data   - the array on the CPU
//
// Pre:  Both arrays have at least this many bytes.
//
// Post: The copy is finished. CL_TRUE makes the CPU wait for it.
//****************************************************************************
void Gpu::copyToGpu(cl_mem buffer, size_t bytes, const void *data){
    check(clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes, data, 0,
                               nullptr, nullptr), "Copy to the GPU");
}// end copyToGpu

//****************************************************************************
// Purpose: Copy an array from the GPU to the CPU.
//
// Parameters: buffer - where to copy from
//             bytes  - how much to copy
//             data   - the array on the CPU
//
// Pre:  Both arrays have at least this many bytes.
//
// Post: The copy is finished. CL_TRUE makes the CPU wait for it.
//****************************************************************************
void Gpu::copyFromGpu(cl_mem buffer, size_t bytes, void *data){
    check(clEnqueueReadBuffer(queue, buffer, CL_TRUE, 0, bytes, data, 0,
                              nullptr, nullptr), "Copy from the GPU");
}// end copyFromGpu

//****************************************************************************
// Purpose: Copy one buffer to another. The CPU is not used.
//
// Parameters: from  - where to copy from
//             to    - where to copy to
//             bytes - how much to copy
//
// Pre:  Both buffers have at least this many bytes.
//
// Post: The copy is in the queue, before any work that is added later.
//****************************************************************************
void Gpu::copyOnGpu(cl_mem from, cl_mem to, size_t bytes){
    check(clEnqueueCopyBuffer(queue, from, to, 0, 0, bytes, 0, nullptr,
                              nullptr), "Copy on the GPU");
}// end copyOnGpu

//****************************************************************************
// Purpose: Copy a flow to the GPU.
//
// Parameters: flow - the flow to copy
//
// Pre:  makeBuffers was called for a grid of this size.
//
// Post: The GPU has the cell types, velocities and pressures.
//****************************************************************************
void Gpu::uploadFlow(const Flow &flow){
    size_t bytes = count * sizeof(double);

    copyToGpu(cells, count * sizeof(int), flow.getCellArray());
    copyToGpu(u, bytes, flow.getUArray());
    copyToGpu(v, bytes, flow.getVArray());
    copyToGpu(p, bytes, flow.getPArray());
}// end uploadFlow

//****************************************************************************
// Purpose: Copy the flow back from the GPU.
//
// Parameters: flow - the flow to change
//
// Pre:  flow has the same size as the flow given to loadFlow.
//
// Post: flow has the velocities and pressures from the GPU.
//****************************************************************************
void Gpu::downloadFlow(Flow &flow){
    size_t bytes = count * sizeof(double);

    copyFromGpu(u, bytes, flow.getUArray());
    copyFromGpu(v, bytes, flow.getVArray());
    copyFromGpu(p, bytes, flow.getPArray());
}// end downloadFlow

//****************************************************************************
// Purpose: Fill a buffer with zeros.
//
// Parameters: buffer - the buffer to fill
//             size   - number of doubles in the buffer
//
// Pre:  size > 0
//
// Post: Every value is 0.
//****************************************************************************
void Gpu::clearBuffer(cl_mem buffer, int size){
    double *zeros = new double[size];

    for(int k = 0; k < size; k++){
        zeros[k] = 0.0;
    }

    copyToGpu(buffer, size * sizeof(double), zeros);
    delete [] zeros;
}// end clearBuffer

//****************************************************************************
// Purpose: Give a kernel a buffer argument.
//
// Parameters: kernel - the kernel
//             number - position of the argument, starting at 0
//             buffer - the buffer
//
// Pre:  The argument is a pointer in the .cl file.
//
// Post: The argument is set until it is changed.
//****************************************************************************
void Gpu::setBufferArg(cl_kernel kernel, int number, cl_mem buffer){
    check(clSetKernelArg(kernel, number, sizeof(buffer), &buffer),
          "Set buffer argument " + to_string(number));
}// end setBufferArg

//****************************************************************************
// Purpose: Give a kernel an int argument.
//
// Parameters: kernel - the kernel
//             number - position of the argument, starting at 0
//             value  - the value
//
// Pre:  The argument is an int in the .cl file.
//
// Post: The argument is set until it is changed.
//****************************************************************************
void Gpu::setIntArg(cl_kernel kernel, int number, int value){
    check(clSetKernelArg(kernel, number, sizeof(value), &value),
          "Set int argument " + to_string(number));
}// end setIntArg

//****************************************************************************
// Purpose: Give a kernel a double argument.
//
// Parameters: kernel - the kernel
//             number - position of the argument, starting at 0
//             value  - the value
//
// Pre:  The argument is a double in the .cl file.
//
// Post: The argument is set until it is changed.
//****************************************************************************
void Gpu::setDoubleArg(cl_kernel kernel, int number, double value){
    check(clSetKernelArg(kernel, number, sizeof(value), &value),
          "Set double argument " + to_string(number));
}// end setDoubleArg

//****************************************************************************
// Purpose: Set the 8 arguments that describe the grid and the fluid. Several
//          kernels have them in the same order.
//
// Parameters: kernel   - the kernel
//             number   - position of the first one (nx)
//             settings - the simulation
//
// Pre:  nx and ny are set.
//
// Post: Arguments number to number + 7 are set.
//****************************************************************************
void Gpu::setFlowArgs(cl_kernel kernel, int number,
                      const Settings &settings){
    setIntArg(kernel, number, nx);
    setIntArg(kernel, number + 1, ny);
    setDoubleArg(kernel, number + 2, settings.dx);
    setDoubleArg(kernel, number + 3, settings.dt);
    setDoubleArg(kernel, number + 4, settings.density);
    setDoubleArg(kernel, number + 5, settings.viscosity);
    setDoubleArg(kernel, number + 6, settings.endSpeed);
    setDoubleArg(kernel, number + 7, settings.continuityWeight);
}// end setFlowArgs

//****************************************************************************
// Purpose: Set the arguments of findLosses in residuals.cl.
//
// Parameters: settings - the simulation
//
// Pre:  makeBuffers was called.
//
// Post: Arguments 3 to 14 are set. findFlowLoss sets 0, 1 and 2.
//****************************************************************************
void Gpu::setLossArgs(const Settings &settings){
    setBufferArg(lossKernel, 3, oldU);
    setBufferArg(lossKernel, 4, oldV);
    setBufferArg(lossKernel, 5, cells);
    setBufferArg(lossKernel, 6, lossValues);
    setFlowArgs(lossKernel, 7, settings);
}// end setLossArgs

//****************************************************************************
// Purpose: Set the arguments of findGradient in gradients.cl.
//
// Parameters: settings - the simulation
//
// Pre:  makeBuffers was called, and pressureScale is set.
//
// Post: Arguments 0 to 15 are set.
//****************************************************************************
void Gpu::setGradientArgs(const Settings &settings){
    setBufferArg(gradientKernel, 0, u);
    setBufferArg(gradientKernel, 1, v);
    setBufferArg(gradientKernel, 2, p);
    setBufferArg(gradientKernel, 3, oldU);
    setBufferArg(gradientKernel, 4, oldV);
    setBufferArg(gradientKernel, 5, cells);
    setBufferArg(gradientKernel, 6, gradient);
    setFlowArgs(gradientKernel, 7, settings);
    setDoubleArg(gradientKernel, 15, pressureScale);
}// end setGradientArgs

//****************************************************************************
// Purpose: Set the arguments of makeDirection in vectors.cl.
//
// Parameters: None
//
// Pre:  makeBuffers was called.
//
// Post: Arguments 0 to 3 are set. makeDirection sets 4 (beta).
//****************************************************************************
void Gpu::setDirectionArgs(){
    setBufferArg(directionKernel, 0, gradient);
    setBufferArg(directionKernel, 1, oldDirection);
    setBufferArg(directionKernel, 2, direction);
    setIntArg(directionKernel, 3, valueCount);
}// end setDirectionArgs

//****************************************************************************
// Purpose: Set the arguments of makeTrial in vectors.cl.
//
// Parameters: settings - the simulation
//
// Pre:  makeBuffers was called.
//
// Post: Arguments 0 to 10 are set. makeTrial sets 11 (step).
//****************************************************************************
void Gpu::setTrialArgs(const Settings &settings){
    setBufferArg(trialKernel, 0, u);
    setBufferArg(trialKernel, 1, v);
    setBufferArg(trialKernel, 2, p);
    setBufferArg(trialKernel, 3, trialU);
    setBufferArg(trialKernel, 4, trialV);
    setBufferArg(trialKernel, 5, trialP);
    setBufferArg(trialKernel, 6, cells);
    setBufferArg(trialKernel, 7, direction);
    setIntArg(trialKernel, 8, count);
    setDoubleArg(trialKernel, 9, settings.endSpeed);
    setDoubleArg(trialKernel, 10, pressureScale);
}// end setTrialArgs

//****************************************************************************
// Purpose: Set the arguments of sweepCoordinates in coordinates.cl.
//
// Parameters: settings - the simulation
//
// Pre:  makeBuffers was called.
//
// Post: Every argument is set except 15 (learningRate) and 16 (color), which
//       sweepCoordinates sets.
//****************************************************************************
void Gpu::setCoordinateArgs(const Settings &settings){
    setBufferArg(coordinateKernel, 0, u);
    setBufferArg(coordinateKernel, 1, v);
    setBufferArg(coordinateKernel, 2, p);
    setBufferArg(coordinateKernel, 3, oldU);
    setBufferArg(coordinateKernel, 4, oldV);
    setBufferArg(coordinateKernel, 5, cells);
    setFlowArgs(coordinateKernel, 6, settings);
    setDoubleArg(coordinateKernel, 14, pressureScale);
    setIntArg(coordinateKernel, 17, settings.maxLineSearch);
}// end setCoordinateArgs

//****************************************************************************
// Purpose: Set the arguments of updateBoundaries in boundaries.cl.
//
// Parameters: isAirfoil - true for the airfoil, false for the water pipe
//
// Pre:  makeBuffers was called.
//
// Post: Every argument is set except 6 (speed), which setBoundarySpeed sets.
//****************************************************************************
void Gpu::setBoundaryArgs(bool isAirfoil){
    int external = 0;               // a kernel argument can not be a bool

    if(isAirfoil){
        external = 1;
    }

    setBufferArg(boundaryKernel, 0, u);
    setBufferArg(boundaryKernel, 1, v);
    setBufferArg(boundaryKernel, 2, p);
    setBufferArg(boundaryKernel, 3, cells);
    setIntArg(boundaryKernel, 4, nx);
    setIntArg(boundaryKernel, 5, ny);
    setIntArg(boundaryKernel, 7, external);
}// end setBoundaryArgs

//****************************************************************************
// Purpose: Set the arguments of predictVelocity and correctVelocity in
//          pressure.cl. The trial buffers hold the predicted velocity.
//
// Parameters: settings - the simulation
//
// Pre:  makeBuffers was called.
//
// Post: Every argument of the two kernels is set.
//****************************************************************************
void Gpu::setVelocityArgs(const Settings &settings){
    setBufferArg(predictKernel, 0, u);
    setBufferArg(predictKernel, 1, v);
    setBufferArg(predictKernel, 2, p);
    setBufferArg(predictKernel, 3, oldU);
    setBufferArg(predictKernel, 4, oldV);
    setBufferArg(predictKernel, 5, cells);
    setBufferArg(predictKernel, 6, trialU);
    setBufferArg(predictKernel, 7, trialV);
    setFlowArgs(predictKernel, 8, settings);

    setBufferArg(correctKernel, 0, trialU);
    setBufferArg(correctKernel, 1, trialV);
    setBufferArg(correctKernel, 2, p);
    setBufferArg(correctKernel, 3, oldU);
    setBufferArg(correctKernel, 4, oldV);
    setBufferArg(correctKernel, 5, cells);
    setBufferArg(correctKernel, 6, u);
    setBufferArg(correctKernel, 7, v);
    setFlowArgs(correctKernel, 8, settings);
}// end setVelocityArgs

//****************************************************************************
// Purpose: Set the arguments of the other kernels in pressure.cl.
//
// Parameters: settings - the simulation
//
// Pre:  makeBuffers was called.
//
// Post: The arguments are set, except the ones that change in every
//       iteration. solvePressure and addScaled set those.
//****************************************************************************
void Gpu::setPressureArgs(const Settings &settings){
    setBufferArg(pressureGradientKernel, 0, trialU);
    setBufferArg(pressureGradientKernel, 1, trialV);
    setBufferArg(pressureGradientKernel, 2, p);
    setBufferArg(pressureGradientKernel, 3, oldU);
    setBufferArg(pressureGradientKernel, 4, oldV);
    setBufferArg(pressureGradientKernel, 5, cells);
    setBufferArg(pressureGradientKernel, 6, pressureGradient);
    setFlowArgs(pressureGradientKernel, 7, settings);

    setBufferArg(matrixKernel, 0, pressureDirection);
    setBufferArg(matrixKernel, 1, cells);
    setBufferArg(matrixKernel, 2, matrixProduct);
    setIntArg(matrixKernel, 3, nx);
    setIntArg(matrixKernel, 4, ny);

    // This is makeDirection from vectors.cl. The new direction replaces the
    // old one in the same buffer.
    setBufferArg(pressureDirectionKernel, 0, pressureGradient);
    setBufferArg(pressureDirectionKernel, 1, pressureDirection);
    setBufferArg(pressureDirectionKernel, 2, pressureDirection);
    setIntArg(pressureDirectionKernel, 3, count);

    setBufferArg(inletKernel, 0, p);
    setBufferArg(inletKernel, 1, cells);
    setIntArg(inletKernel, 2, nx);
    setIntArg(inletKernel, 3, ny);
}// end setPressureArgs

//****************************************************************************
// Purpose: Run a kernel.
//
// Parameters: kernel - the kernel
//             copies - how many copies to run at the same time. Each copy
//                      gets its own number from get_global_id(0).
//
// Pre:  Every argument of the kernel is set.
//
// Post: The work is in the queue.
//****************************************************************************
void Gpu::runKernel(cl_kernel kernel, int copies){
    size_t globalSize = copies;

    check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &globalSize,
                                 nullptr, 0, nullptr, nullptr),
          "Run kernel");
}// end runKernel

//****************************************************************************
// Purpose: Save the velocity before a new time step.
//
// Parameters: None
//
// Pre:  loadFlow was called.
//
// Post: The old velocity is a copy of the current velocity.
//****************************************************************************
void Gpu::beginTimeStep(){
    size_t bytes = count * sizeof(double);

    copyOnGpu(u, oldU, bytes);
    copyOnGpu(v, oldV, bytes);
}// end beginTimeStep

//****************************************************************************
// Purpose: Change the inlet speed.
//
// Parameters: speed - the new speed, m/s
//
// Pre:  loadFlow was called.
//
// Post: Every boundary cell on the GPU matches the new speed.
//****************************************************************************
void Gpu::setBoundarySpeed(double speed){
    currentSpeed = speed;
    setDoubleArg(boundaryKernel, 6, speed);
    runKernel(boundaryKernel, count);
}// end setBoundarySpeed

//****************************************************************************
// Purpose: Update the outlets after a time step is solved.
//
// Parameters: None
//
// Pre:  setBoundarySpeed was called for this time step.
//
// Post: The outlets have the velocity of the fluid next to them.
//****************************************************************************
void Gpu::finishTimeStep(){
    setBoundarySpeed(currentSpeed);
}// end finishTimeStep
