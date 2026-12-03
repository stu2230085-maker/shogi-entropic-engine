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

# Main USI engine executable
add_executable(shogi_engine
    src/main.cpp
)
target_link_libraries(shogi_engine PRIVATE shogi_core)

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

    add_executable(shogi_feature_dump
        src/eval/feature_dump_main.cpp
    )
    target_link_libraries(shogi_feature_dump PRIVATE shogi_core)

    include(GoogleTest)
    gtest_discover_tests(shogi_tests)
endif()
