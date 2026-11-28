cmake_minimum_required(VERSION 3.21)
project(vMAR_MLP_RL VERSION 0.0.1 LANGUAGES C)
set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
# The shared C ABI links the existing static vMAR/vMAR.MLP dependencies.
# Ensure those dependencies are compiled as position-independent code.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(VMAR_MLP_RL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../g11r_examples"
    CACHE PATH "Path to the validated G1.1-R RL consumer source")
set(VMAR_MLP_RL_MLP_SOURCE_DIR "" CACHE PATH
    "Optional current vMAR.MLP C23 source directory; omit for installed vMARMLP")
if(VMAR_MLP_RL_MLP_SOURCE_DIR)
  if(NOT EXISTS "${VMAR_MLP_RL_MLP_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "VMAR_MLP_RL_MLP_SOURCE_DIR must point to vMAR.MLP")
  endif()
  # The source dependency registers its own CTest entries unconditionally.
  # Do not use EXCLUDE_FROM_ALL here: that registers tests whose executables
  # are not built by the default target (CTest would report Not Run).
  # A full build now includes dependency tests, so full CTest is meaningful.
  add_subdirectory("${VMAR_MLP_RL_MLP_SOURCE_DIR}"
                   "${CMAKE_CURRENT_BINARY_DIR}/vmar-mlp-dependency")
else()
  find_package(vMARMLP CONFIG REQUIRED)
endif()

add_library(vmar_mlp_rl STATIC
  src/rl_public.c
  "${VMAR_MLP_RL_SOURCE_DIR}/src/rl.c"
  "${VMAR_MLP_RL_SOURCE_DIR}/src/rl_episode.c"
  "${VMAR_MLP_RL_SOURCE_DIR}/adapters/rl_mlp.c")
add_library(vmar::mlp_rl ALIAS vmar_mlp_rl)
set_target_properties(vmar_mlp_rl PROPERTIES EXPORT_NAME mlp_rl)
target_include_directories(vmar_mlp_rl
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:include>
  PRIVATE "${VMAR_MLP_RL_SOURCE_DIR}/include")
target_link_libraries(vmar_mlp_rl PUBLIC vmar::mlp)
option(VMAR_MLP_RL_BUILD_SHARED "Build a shared C23 ABI for Python/FFI" ON)
if(VMAR_MLP_RL_BUILD_SHARED)
  add_library(vmar_mlp_rl_shared SHARED
    src/rl_public.c src/ffi.c
    "${VMAR_MLP_RL_SOURCE_DIR}/src/rl.c"
    "${VMAR_MLP_RL_SOURCE_DIR}/src/rl_episode.c"
    "${VMAR_MLP_RL_SOURCE_DIR}/src/simulation.c"
    "${VMAR_MLP_RL_SOURCE_DIR}/adapters/rl_mlp.c")
  add_library(vmar::mlp_rl_shared ALIAS vmar_mlp_rl_shared)
  set_target_properties(vmar_mlp_rl_shared PROPERTIES
    OUTPUT_NAME vmar_mlp_rl EXPORT_NAME mlp_rl_shared)
  target_include_directories(vmar_mlp_rl_shared
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:include>
    PRIVATE "${VMAR_MLP_RL_SOURCE_DIR}/include")
  target_link_libraries(vmar_mlp_rl_shared PUBLIC vmar::mlp)
endif()
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(vmar_mlp_rl PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_executable(vmar_mlp_rl_contracts tests/test_rl_public.c)
target_link_libraries(vmar_mlp_rl_contracts PRIVATE vmar::mlp_rl)
add_test(NAME vmar_mlp_rl_public_contracts COMMAND vmar_mlp_rl_contracts)
add_executable(vmar_mlp_rl_public_fixture tests/rl_public_fixture.c)
target_link_libraries(vmar_mlp_rl_public_fixture PRIVATE vmar::mlp_rl)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
install(TARGETS vmar_mlp_rl EXPORT vMARMLPRLTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(VMAR_MLP_RL_BUILD_SHARED)
  install(TARGETS vmar_mlp_rl_shared EXPORT vMARMLPRLTargets
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(DIRECTORY include/vmar_mlp_rl DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT vMARMLPRLTargets NAMESPACE vmar::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vMARMLPRL)
configure_package_config_file(cmake/vMARMLPRLConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPRLConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vMARMLPRL)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPRLConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPRLConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/vMARMLPRLConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vMARMLPRL)
