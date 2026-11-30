cmake_minimum_required(VERSION 3.20)
project(lab2 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(submission src/main.cu src/kernels.cu)
target_include_directories(submission PRIVATE include)
target_link_libraries(submission PRIVATE CUDA::cublas)
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CUDA_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD_REQUIRED ON)

# Архитектуру GPU можно задать явно: -DCMAKE_CUDA_ARCHITECTURES=<arch>. Без этого CMake подберёт
# архитектуру по доступному оборудованию при сборке.
