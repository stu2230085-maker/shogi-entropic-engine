cmake_minimum_required(VERSION 3.20)

project(shogi_entropic_engine
    VERSION 0.1.0
    DESCRIPTION "C++17 Shogi AI engine with Entropic Risk Measure and KL-regularized MCTS"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SHOGI_BUILD_TESTS "Build GoogleTest unit tests" ON)
option(SHOGI_USE_ONNXRUNTIME "Enable ONNX Runtime inference backend" OFF)

# Core library (modules will be added incrementally per phase)
add_library(shogi_core STATIC
    src/math/value_distribution.cpp
    src/math/entropic_risk.cpp
    src/math/variational_mcts.cpp
    src/board/bitboard.cpp
    src/board/zobrist.cpp
    src/board/position.cpp
    src/board/movegen.cpp
    src/eval/policy_index.cpp
    src/eval/feature_encoder.cpp
    src/eval/dummy_evaluator.cpp
    src/search/mcts.cpp
    src/usi/usi_protocol.cpp
)
target_include_directories(shogi_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(shogi_core PRIVATE /W4)
else()
    target_compile_options(shogi_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(SHOGI_ORT_LIB_DIR "")
if(SHOGI_USE_ONNXRUNTIME)
    if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
        set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
    endif()

    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS
            "${ONNXRUNTIME_ROOT}/include"
            "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session"
        REQUIRED
    )
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        HINTS
            "${ONNXRUNTIME_ROOT}/lib"
            "${ONNXRUNTIME_ROOT}/lib64"
        REQUIRED
    )
    get_filename_component(SHOGI_ORT_LIB_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)

    target_sources(shogi_core PRIVATE src/eval/onnx_evaluator.cpp)
    target_compile_definitions(shogi_core PUBLIC SHOGI_USE_ONNXRUNTIME=1)
    target_include_directories(shogi_core PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
    target_link_libraries(shogi_core PUBLIC "${ONNXRUNTIME_LIBRARY}")
endif()

function(shogi_apply_rpath target_name)
    if(SHOGI_USE_ONNXRUNTIME AND SHOGI_ORT_LIB_DIR)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "${SHOGI_ORT_LIB_DIR}"
            INSTALL_RPATH "${SHOGI_ORT_LIB_DIR}"
        )
    endif()
endfunction()

# Main USI engine executable
add_executable(shogi_engine
    src/main.cpp
)
target_link_libraries(shogi_engine PRIVATE shogi_core)
shogi_apply_rpath(shogi_engine)

# Inference & MCTS benchmark CLI
add_executable(shogi_bench
    src/bench_main.cpp
)
target_link_libraries(shogi_bench PRIVATE shogi_core)
shogi_apply_rpath(shogi_bench)

# Unit tests
if(SHOGI_BUILD_TESTS)
    include(CTest)
    enable_testing()

    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_executable(shogi_tests
        tests/smoke_test.cpp
        tests/math_test.cpp
        tests/board_test.cpp
        tests/perft_test.cpp
        tests/encoder_test.cpp
        tests/search_test.cpp
    )
    target_link_libraries(shogi_tests PRIVATE
        shogi_core
        GTest::gtest_main
    )
    shogi_apply_rpath(shogi_tests)

    add_executable(shogi_feature_dump
        src/eval/feature_dump_main.cpp
    )
    target_link_libraries(shogi_feature_dump PRIVATE shogi_core)
    shogi_apply_rpath(shogi_feature_dump)

    include(GoogleTest)
    gtest_discover_tests(shogi_tests)
endif()
