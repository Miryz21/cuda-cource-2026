cmake_minimum_required(VERSION 3.20)
project(lab5 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# cuDNN: вне стандартных путей каталог задаётся через -DCUDNN_ROOT=<префикс> (внутри include/ и
# lib/) или переменной окружения CUDNN_ROOT.
set(CUDNN_HINTS ${CUDNN_ROOT} "$ENV{CUDNN_ROOT}" ${CUDAToolkit_INCLUDE_DIRS})
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDNN_HINTS}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDNN_HINTS} ${CUDAToolkit_LIBRARY_DIR}
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN не найден: укажите -DCUDNN_ROOT=<префикс>")
endif()

add_executable(
  submission
  src/main.cu
  src/data.cu
  src/layernorm.cu
  src/softmax_ce.cu
  src/compact.cu
  src/net.cu
  src/checkpoint.cu
  src/prepare.cu
  src/train.cu
  src/eval.cu)
target_include_directories(submission PRIVATE include ${CUDNN_INCLUDE_DIR})
target_link_libraries(submission PRIVATE CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})
set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CUDA_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD_REQUIRED ON)
