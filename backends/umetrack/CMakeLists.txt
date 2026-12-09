# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: CC-BY-NC-4.0

set(FHT_GLIBC_COMPAT "-include${PROJECT_SOURCE_DIR}/backends/mercury/glibc_compat.h")

add_library(fht_umetrack_geometry STATIC src/umetrack_geometry.cpp)
target_include_directories(fht_umetrack_geometry PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(fht_umetrack_geometry PRIVATE -Wall -Wextra -Wshadow -ffp-contract=off ${FHT_GLIBC_COMPAT})
set_target_properties(fht_umetrack_geometry PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)

set(FHT_ONNXRUNTIME_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/backends/mercury/third_party/onnxruntime/include"
    CACHE PATH "ONNX Runtime C/C++ headers")
set(FHT_ONNXRUNTIME_LIBRARY "${PROJECT_SOURCE_DIR}/build/lib/libonnxruntime.so.1"
    CACHE FILEPATH "libonnxruntime (backends/mercury/build.sh puts it in build/lib)")
if(NOT EXISTS "${FHT_ONNXRUNTIME_LIBRARY}")
  message(FATAL_ERROR "UmeTrack needs ONNX Runtime: ${FHT_ONNXRUNTIME_LIBRARY} not found "
                      "(run backends/mercury/build.sh, or set FHT_ONNXRUNTIME_LIBRARY)")
endif()
add_library(fht_onnxruntime SHARED IMPORTED)
set_target_properties(fht_onnxruntime PROPERTIES IMPORTED_LOCATION "${FHT_ONNXRUNTIME_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${FHT_ONNXRUNTIME_INCLUDE_DIR}")

option(FHT_UMETRACK_NCNN "Run UmeTrack's image backbone in ncnn (backends/umetrack/build_ncnn.sh builds it)" ON)
set(FHT_NCNN_DIR "${PROJECT_SOURCE_DIR}/build/ncnn" CACHE PATH "ncnn, as backends/umetrack/build_ncnn.sh installs it")
if(FHT_UMETRACK_NCNN)
  if(NOT EXISTS "${FHT_NCNN_DIR}/lib/libncnn.a" OR NOT EXISTS "${FHT_NCNN_DIR}/include/ncnn/net.h")
    message(FATAL_ERROR "UmeTrack's backbone needs ncnn: ${FHT_NCNN_DIR} has no libncnn.a "
                        "(run backends/umetrack/build_ncnn.sh, set FHT_NCNN_DIR, or -DFHT_UMETRACK_NCNN=OFF)")
  endif()
  find_package(Threads REQUIRED)
  add_library(fht_ncnn STATIC IMPORTED)
  set_target_properties(fht_ncnn PROPERTIES IMPORTED_LOCATION "${FHT_NCNN_DIR}/lib/libncnn.a"
    INTERFACE_INCLUDE_DIRECTORIES "${FHT_NCNN_DIR}/include/ncnn" INTERFACE_LINK_LIBRARIES Threads::Threads)
endif()

add_library(fht_umetrack_tracker STATIC src/umetrack_tracker.cpp src/onnx_network.cpp)
target_link_libraries(fht_umetrack_tracker PUBLIC fht_umetrack_geometry fht_onnxruntime)
target_compile_options(fht_umetrack_tracker PRIVATE -Wall -Wextra -Wshadow -ffp-contract=off ${FHT_GLIBC_COMPAT})
set_target_properties(fht_umetrack_tracker PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
if(FHT_UMETRACK_NCNN)
  target_sources(fht_umetrack_tracker PRIVATE src/ncnn_backbone.cpp)
  target_include_directories(fht_umetrack_tracker PRIVATE "${PROJECT_SOURCE_DIR}/core")
  target_link_libraries(fht_umetrack_tracker PUBLIC fht_ncnn)
  target_compile_definitions(fht_umetrack_tracker PUBLIC FHT_UMETRACK_WITH_NCNN=1)
endif()

get_filename_component(_fht_ort_dir "${FHT_ONNXRUNTIME_LIBRARY}" DIRECTORY)
add_library(fht_backend_umetrack MODULE src/fht_backend_umetrack.cpp "${PROJECT_SOURCE_DIR}/core/json.cpp")
target_include_directories(fht_backend_umetrack PRIVATE "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/core")
target_link_libraries(fht_backend_umetrack PRIVATE fht_umetrack_tracker)
target_compile_options(fht_backend_umetrack PRIVATE -Wall -Wextra -Wshadow ${FHT_GLIBC_COMPAT})
target_link_options(fht_backend_umetrack PRIVATE "-Wl,-z,defs"
                    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/fht_backend.exports")
set_target_properties(fht_backend_umetrack PROPERTIES PREFIX "lib" OUTPUT_NAME "fht_backend_umetrack"
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  BUILD_RPATH "$ORIGIN;${_fht_ort_dir}" INSTALL_RPATH "$ORIGIN"
  LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/fht_backend.exports")

if(FHT_BUILD_TESTS)
  add_executable(umetrack_geometry_test tests/umetrack_geometry_test.cpp)
  target_link_libraries(umetrack_geometry_test PRIVATE fht_umetrack_geometry fht_core)
  add_executable(umetrack_tracker_test tests/umetrack_tracker_test.cpp)
  target_link_libraries(umetrack_tracker_test PRIVATE fht_umetrack_tracker fht_core)
  add_executable(umetrack_backend_test tests/umetrack_backend_test.cpp)
  target_link_libraries(umetrack_backend_test PRIVATE fht_core)
  add_dependencies(umetrack_backend_test fht_backend_umetrack)
  target_compile_definitions(umetrack_backend_test PRIVATE
    FHT_UMETRACK_BACKEND_PATH="$<TARGET_FILE:fht_backend_umetrack>" FHT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
  foreach(t umetrack_geometry_test umetrack_tracker_test umetrack_backend_test)
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wshadow)
    set_target_properties(${t} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  endforeach()
  add_test(NAME umetrack_geometry COMMAND umetrack_geometry_test)
  add_test(NAME umetrack_tracker COMMAND umetrack_tracker_test)
  add_test(NAME umetrack_backend COMMAND umetrack_backend_test)
endif()
