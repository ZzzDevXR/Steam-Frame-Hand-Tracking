# SPDX-FileCopyrightText: 2026 ZzzDevXR
# SPDX-License-Identifier: MIT
add_library(fht_backend_fake MODULE fake_backend.cpp)
target_include_directories(fht_backend_fake PRIVATE "${PROJECT_SOURCE_DIR}/include")
set_target_properties(fht_backend_fake PROPERTIES
  PREFIX "lib"
  CXX_VISIBILITY_PRESET hidden
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_executable(fht_core_tests test_core.cpp)
target_link_libraries(fht_core_tests PRIVATE fht_core fht_core_shared)
target_compile_options(fht_core_tests PRIVATE -Wall -Wextra -Wshadow)
target_compile_definitions(fht_core_tests PRIVATE FHT_FAKE_BACKEND="$<TARGET_FILE:fht_backend_fake>")
set_target_properties(fht_core_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_dependencies(fht_core_tests fht_backend_fake)

add_test(NAME core COMMAND fht_core_tests)

add_executable(fht_hybrid_tests test_hybrid.cpp)
target_link_libraries(fht_hybrid_tests PRIVATE fht_core)
target_compile_options(fht_hybrid_tests PRIVATE -Wall -Wextra -Wshadow)
set_target_properties(fht_hybrid_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME hybrid COMMAND fht_hybrid_tests)

add_executable(fht_wrist_button_tests test_wrist_button.cpp)
target_include_directories(fht_wrist_button_tests PRIVATE "${PROJECT_SOURCE_DIR}/hand-ray/src")
target_compile_options(fht_wrist_button_tests PRIVATE -Wall -Wextra -Wshadow)
set_target_properties(fht_wrist_button_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_test(NAME wrist_button COMMAND fht_wrist_button_tests)
