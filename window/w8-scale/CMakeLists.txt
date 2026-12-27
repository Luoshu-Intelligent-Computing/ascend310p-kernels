cmake_minimum_required(VERSION 3.20)
project(w8_scale LANGUAGES CXX)
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
set(SOC_VERSION Ascend310P3)
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(scale_device SHARED scale.cpp)
add_library(w8_scale SHARED launch.cpp)
add_dependencies(w8_scale scale_device)
target_include_directories(w8_scale PRIVATE "${CMAKE_BINARY_DIR}/include/scale_device" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_libraries(w8_scale PRIVATE scale_device)
set(CMAKE_SKIP_RPATH FALSE)
set_target_properties(w8_scale PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
                      BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")

ascendc_library(swiglu_scale_device SHARED swiglu.cpp)
add_library(swiglu_scale SHARED swiglu_launch.cpp)
add_dependencies(swiglu_scale swiglu_scale_device)
target_include_directories(swiglu_scale PRIVATE "${CMAKE_BINARY_DIR}/include/swiglu_scale_device" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_libraries(swiglu_scale PRIVATE swiglu_scale_device)
set_target_properties(swiglu_scale PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
                      BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")

ascendc_library(prefill_scale_device SHARED prefill.cpp)
add_library(prefill_scale SHARED prefill_launch.cpp)
add_dependencies(prefill_scale prefill_scale_device)
target_include_directories(prefill_scale PRIVATE "${CMAKE_BINARY_DIR}/include/prefill_scale_device" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_libraries(prefill_scale PRIVATE prefill_scale_device)
set_target_properties(prefill_scale PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
                      BUILD_WITH_INSTALL_RPATH TRUE INSTALL_RPATH "$ORIGIN")
