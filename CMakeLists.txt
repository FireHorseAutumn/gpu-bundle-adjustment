cmake_minimum_required(VERSION 3.20)

# Host compiler: when the default g++ is newer than nvcc supports, prefer
# g++-15; otherwise fall back to the override flag with -std=c++20 (newer
# libstdc++ headers do not parse under nvcc's c++17 mode). Runs before
# project(), where CMAKE_CXX_COMPILER* are not yet known.
find_program(_cxx_compiler NAMES $ENV{CXX} c++ g++)
if(_cxx_compiler)
    execute_process(COMMAND ${_cxx_compiler} -dumpversion
                    OUTPUT_VARIABLE _gcc_version OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
endif()
if(_gcc_version VERSION_GREATER_EQUAL 16)
    find_program(_gcc15 NAMES g++-15)
    if(_gcc15)
        set(CMAKE_CUDA_HOST_COMPILER "${_gcc15}")
    else()
        set(CMAKE_CUDA_FLAGS_INIT "-allow-unsupported-compiler -std=c++20")
    endif()
endif()

project(gpu-bundle-adjustment LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
if(CMAKE_CUDA_HOST_COMPILER)
    set(CMAKE_CUDA_STANDARD 17)
else()
    set(CMAKE_CUDA_STANDARD 20)
endif()
set(CMAKE_CUDA_ARCHITECTURES native)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Ceres REQUIRED)

add_library(gba INTERFACE)
target_include_directories(gba INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(gba INTERFACE
    CUDA::cudart CUDA::cublas Eigen3::Eigen
)

add_library(gba_bal STATIC src/bal_reader.cpp)
target_link_libraries(gba_bal PUBLIC gba)

add_library(gba_sparse_schur STATIC src/sparse_schur.cpp)
target_link_libraries(gba_sparse_schur PUBLIC gba)

# CHOLMOD (SuiteSparse): the sparse Schur factorization engine when
# present: supernodal LL^T on BLAS, the same engine the Ceres oracle's
# SPARSE_SCHUR uses. Without it the solve falls back to Eigen's scalar
# simplicial LDL^T (correct but dense-class work on these camera graphs:
# measured Cholesky fill is 2-3x matrix nnz, over 60% of dense).
find_path(SUITESPARSE_INCLUDE_DIR cholmod.h PATH_SUFFIXES suitesparse)
find_library(CHOLMOD_LIBRARY cholmod)
if(SUITESPARSE_INCLUDE_DIR AND CHOLMOD_LIBRARY)
    message(STATUS "CHOLMOD found: sparse Schur uses supernodal LL^T")
    target_compile_definitions(gba_sparse_schur PUBLIC GBA_HAVE_CHOLMOD)
    target_include_directories(gba_sparse_schur PUBLIC ${SUITESPARSE_INCLUDE_DIR})
    target_link_libraries(gba_sparse_schur PUBLIC ${CHOLMOD_LIBRARY})
else()
    message(STATUS "CHOLMOD not found: sparse Schur falls back to Eigen simplicial LDL^T")
endif()

add_executable(bench_ceres benchmarks/bench_ceres.cpp)
target_link_libraries(bench_ceres PRIVATE gba_bal Ceres::ceres)

add_executable(quantize_bal tools/quantize_bal.cu)
target_link_libraries(quantize_bal PRIVATE gba_bal)

add_executable(fp8_residual_probe tools/fp8_residual_probe.cu)
target_link_libraries(fp8_residual_probe PRIVATE gba_bal)

add_library(gba_lm STATIC src/lm.cu)
target_link_libraries(gba_lm PUBLIC gba_bal gba_sparse_schur)

add_executable(bench_bal benchmarks/bench_bal.cpp)
target_link_libraries(bench_bal PRIVATE gba_lm)

add_executable(test_schur tests/test_schur.cu)
target_link_libraries(test_schur PRIVATE gba)

add_executable(test_vs_ceres tests/test_vs_ceres.cpp)
target_link_libraries(test_vs_ceres PRIVATE gba_lm)

add_executable(test_launch_bounds tests/test_launch_bounds.cpp)
target_link_libraries(test_launch_bounds PRIVATE gba_lm)

add_executable(test_sparse_schur tests/test_sparse_schur.cpp)
target_link_libraries(test_sparse_schur PRIVATE gba_sparse_schur)

enable_testing()
add_test(NAME schur COMMAND test_schur)
add_test(NAME vs_ceres COMMAND test_vs_ceres
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME launch_bounds COMMAND test_launch_bounds)
add_test(NAME sparse_schur COMMAND test_sparse_schur)
