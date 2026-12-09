# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(frame_hand_tracking VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(FHT_BUILD_CORE "Build the core library (libfht_core) and its tools" ON)
option(FHT_BUILD_TESTS "Build the unit tests" ON)
option(FHT_ALLOW_NONCOMMERCIAL "Allow building non-commercial (CC BY-NC) parts such as the UmeTrack add-on" OFF)
set(FHT_CPU "generic" CACHE STRING "Target CPU: generic, or frame (Steam Frame: Cortex-A720/X4/A520 features)")
set_property(CACHE FHT_CPU PROPERTY STRINGS generic frame)
set(FHT_OUTPUT_DIR "${PROJECT_SOURCE_DIR}/build" CACHE PATH "Where lib/ and bin/ go (run.sh loads build/lib)")

if(FHT_CPU STREQUAL "frame")
  add_compile_options(-march=armv8.2-a+crc+dotprod+fp16+i8mm)
elseif(NOT FHT_CPU STREQUAL "generic")
  message(FATAL_ERROR "FHT_CPU must be generic or frame")
endif()

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${FHT_OUTPUT_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${FHT_OUTPUT_DIR}/bin")

if(FHT_BUILD_CORE)
  add_subdirectory(core)
endif()

if(FHT_BUILD_TESTS AND FHT_BUILD_CORE)
  enable_testing()
  add_subdirectory(tests)
endif()

if(FHT_ALLOW_NONCOMMERCIAL AND FHT_BUILD_CORE)
  add_subdirectory(backends/umetrack)
endif()
