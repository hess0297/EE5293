cmake_minimum_required(VERSION 3.16)
project(CFD_GPU_FineGrid LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenCL REQUIRED)
find_package(OpenMP REQUIRED)
add_executable(CFD_GPU_FineGrid main.cpp simulation.cpp Flow.cpp
               geometry.cpp output.cpp gpuSetup.cpp gpuMath.cpp
               gpuPressure.cpp optimizer.cpp)
target_link_libraries(CFD_GPU_FineGrid PRIVATE OpenCL::OpenCL OpenMP::OpenMP_CXX)
