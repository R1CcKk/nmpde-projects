cmake_minimum_required(VERSION 3.12.0)

find_package(deal.II 9.3.1 REQUIRED
  HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR} $ENV{mkDealiiPrefix})
deal_ii_initialize_cached_variables()

project(nmpde_project_7 LANGUAGES CXX C)

if(NOT DEAL_II_WITH_MPI OR NOT DEAL_II_WITH_P4EST OR NOT DEAL_II_WITH_TRILINOS)
  message(FATAL_ERROR "Project 7 requires deal.II with MPI, p4est and Trilinos.")
endif()

add_executable(project-07
  src/main.cpp
  src/AdvectionDiffusionReaction.cpp
  src/ADROperator.cpp
  src/SimulationParameters.cpp
  include/ADROperator.hpp)
target_include_directories(project-07 PRIVATE include)
deal_ii_setup_target(project-07)
