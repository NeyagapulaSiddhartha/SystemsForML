cmake_minimum_required(VERSION 3.20)
project(PyTorchSimCostModel LANGUAGES CXX C)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_llvm_library(PyTorchSimCostModel MODULE PyTorchSimCostModel.cpp
  PARTIAL_SOURCES_INTENDED
  DEPENDS MLIRAffineDialect MLIRMemRefDialect MLIRFuncDialect
)
target_link_libraries(PyTorchSimCostModel PRIVATE
  MLIRIR MLIRPass MLIRSupport MLIRAffineDialect MLIRMemRefDialect MLIRFuncDialect
)
