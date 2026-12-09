# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZSTD REQUIRED IMPORTED_TARGET libzstd)
find_package(Threads REQUIRED)

add_library(fht_core STATIC
  json.cpp
  sha256.cpp
  catalog.cpp
  plugin.cpp
  hybrid.cpp
  head_pose.cpp
  replay.cpp
  sources.cpp)
target_include_directories(fht_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../include" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(fht_core PUBLIC PkgConfig::ZSTD Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(fht_core PRIVATE -Wall -Wextra -Wshadow)
set_target_properties(fht_core PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON)

if(FHT_CORE_STATIC_ONLY)
  return()
endif()

add_library(fht_core_shared SHARED c_api.cpp)
target_link_libraries(fht_core_shared PRIVATE fht_core)
target_compile_definitions(fht_core_shared PRIVATE FHT_CORE_VERSION="${PROJECT_VERSION}")
target_compile_options(fht_core_shared PRIVATE -Wall -Wextra -Wshadow)
set_target_properties(fht_core_shared PROPERTIES
  OUTPUT_NAME fht_core
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  LINK_FLAGS "-Wl,--no-undefined")

foreach(tool fht_catalog fht_replay_info fht_head_probe)
  string(REPLACE "_" "-" exe "${tool}")
  add_executable(${exe} tools/${tool}.cpp)
  target_link_libraries(${exe} PRIVATE fht_core)
  target_compile_options(${exe} PRIVATE -Wall -Wextra -Wshadow)
endforeach()

add_executable(fht-replay-track tools/fht_replay_track.cpp)
target_link_libraries(fht-replay-track PRIVATE fht_core_shared fht_core)
target_compile_options(fht-replay-track PRIVATE -Wall -Wextra -Wshadow)
set_target_properties(fht-replay-track PROPERTIES BUILD_RPATH "$ORIGIN/../lib" INSTALL_RPATH "$ORIGIN/../lib")
