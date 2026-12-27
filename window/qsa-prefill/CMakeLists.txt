cmake_minimum_required(VERSION 3.20)
project(qsa_prefill LANGUAGES CXX)

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
set(SOC_VERSION Ascend310P3)
include("${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")

ascendc_library(qsa_prefill_device SHARED qsa_prefill.cpp)
option(QSA_STRIPE_PIPELINE "Overlap sparse KV reads and cube operations" OFF)
if(QSA_STRIPE_PIPELINE)
    ascendc_compile_definitions(qsa_prefill_device PRIVATE QSA_STRIPE_PIPELINE)
endif()
add_library(qsa_prefill SHARED launch.cpp)
add_dependencies(qsa_prefill qsa_prefill_device)
target_include_directories(qsa_prefill PRIVATE
    "${CMAKE_BINARY_DIR}/include/qsa_prefill_device"
    "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_libraries(qsa_prefill PRIVATE qsa_prefill_device)
set(CMAKE_SKIP_RPATH FALSE)
set_target_properties(qsa_prefill PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN")
