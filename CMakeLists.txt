cmake_minimum_required(VERSION 3.15)
project(GTSim VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(gtsim_core STATIC
  src/device_profile.cpp
  src/architecture.cpp
  src/placement.cpp
  src/scheduler.cpp
  src/subpartition.cpp
  src/sm.cpp
  src/gpu.cpp
  src/simulator.cpp)
target_include_directories(gtsim_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
add_library(gtsim_region_cache SHARED src/region_cache.cpp)
set_target_properties(gtsim_region_cache PROPERTIES PREFIX "")

file(RELATIVE_PATH GTSIM_DATA_FROM_BIN "${CMAKE_INSTALL_FULL_BINDIR}"
     "${CMAKE_INSTALL_FULL_DATADIR}/gtsim/configs")
target_compile_definitions(gtsim_core PRIVATE
  GTSIM_SOURCE_CONFIGS="${CMAKE_CURRENT_SOURCE_DIR}/configs"
  GTSIM_DATA_FROM_BIN="${GTSIM_DATA_FROM_BIN}")

add_library(gtsim_gemm_graph OBJECT workloads/gemm/gemm_h100.cpp workloads/gemm/gemm_ppu15.cpp)
target_link_libraries(gtsim_gemm_graph PRIVATE gtsim_core)
add_executable(gtsim_gemm workloads/gemm/main.cpp $<TARGET_OBJECTS:gtsim_gemm_graph>)
target_link_libraries(gtsim_gemm PRIVATE gtsim_core)
add_executable(gtsim_ir workloads/tilelang/main.cpp)
target_link_libraries(gtsim_ir PRIVATE gtsim_core)

add_executable(gtsim_fa3 workloads/fa3/fa3_h100.cpp)
target_link_libraries(gtsim_fa3 PRIVATE gtsim_core)

include(CTest)
if(BUILD_TESTING)
  add_executable(completion_queue_tests tests/completion_queues.cpp)
  target_link_libraries(completion_queue_tests PRIVATE gtsim_core)
  add_test(NAME completion_queues_and_range_locks COMMAND completion_queue_tests)
  add_executable(shared_array_tests tests/shared_array.cpp)
  target_link_libraries(shared_array_tests PRIVATE gtsim_core)
  add_test(NAME shared_array_ownership COMMAND shared_array_tests)
  add_executable(memory_retry_tests tests/memory_retry.cpp)
  target_link_libraries(memory_retry_tests PRIVATE gtsim_core)
  add_test(NAME memory_retry_order COMMAND memory_retry_tests)
  add_executable(atomic_tests tests/atomic.cpp)
  target_link_libraries(atomic_tests PRIVATE gtsim_core)
  add_test(NAME atomic_rmw COMMAND atomic_tests)
  add_executable(fabric_tests tests/fabric.cpp)
  target_link_libraries(fabric_tests PRIVATE gtsim_core)
  add_test(NAME dynamic_ce_fabric COMMAND fabric_tests)
  add_executable(portability_tests tests/portability.cpp $<TARGET_OBJECTS:gtsim_gemm_graph>)
  target_link_libraries(portability_tests PRIVATE gtsim_core)
  target_include_directories(portability_tests PRIVATE workloads/gemm)
  add_test(NAME architecture_portability COMMAND portability_tests)
  foreach(scenario shared_duplex_budget repeated_writeback_batches bounded_cache_flow shared_request_rate dynamic_block_dispatch dynamic_collectives write_miss_policy local_cache_fabric global_payload_service global_payload_replay effective_cache_ranges partial_writeback copy_backpressure kvd_cache_hierarchy work_validation cooperative_timing slot_reuse destination_port ppu_gemm_dependencies
                   dram_service fu_arbitration output_write_timing issue_release_timing tsm_bank_words)
    add_test(NAME ${scenario} COMMAND portability_tests ${scenario})
  endforeach()
  add_test(NAME gemm_smoke COMMAND gtsim_gemm 512 512 512)
  add_test(NAME fa3_smoke COMMAND gtsim_fa3 1 1 1 128 128)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME tile_microarchitecture_basic
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_basic.py $<TARGET_FILE:gtsim_region_cache>)
    add_test(NAME tile_region_model
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_model.py)
    add_test(NAME tile_region_aggregate
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_aggregate.py)
    add_test(NAME tile_region_samples
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_samples.py)
    add_test(NAME tile_region_domains
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_domains.py)
    add_test(NAME tile_region_memory
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_memory.py $<TARGET_FILE:gtsim_region_cache>)
    add_test(NAME tile_region_tir
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_tir.py $<TARGET_FILE:gtsim_ir> $<TARGET_FILE:gtsim_region_cache>)
    add_test(NAME tile_region_coverage
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_coverage.py)
    add_test(NAME tile_region_bundle
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_bundle.py)
    add_test(NAME tile_region_bundle_coverage
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_bundle_coverage.py)
    add_test(NAME tile_region_frontier
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_frontier.py)
    add_test(NAME tile_region_semantics
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_semantics.py)
    add_test(NAME tile_region_state_effects
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_state_effects.py)
    add_test(NAME tile_region_loop_state
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/region_loop_state.py)
    add_test(NAME tilelang_cta_templates
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cta_templates.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME memory_retry_fidelity
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_retry.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_geometry_cache
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/adaptor_geometry.py)
    add_test(NAME tilelang_dag_cache
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/dag_cache.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_adaptor_optimization
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/adaptor_optimization.py)
    add_test(NAME tilelang_official_coverage
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/issue9_coverage.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_bind_values
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tilelang_bind.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME ppu_dependency_latency
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/issue8_latency.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_fabric_trace
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/fabric_cli.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME ppu_parameter_sources
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/issue7_parameters.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME ppu_compute_costs
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/issue7_compute.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_device_ir
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tilelang_ir.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_pointwise_ir
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tilelang_ir.py $<TARGET_FILE:gtsim_ir> pointwise)
    add_test(NAME tilelang_softmax_ir
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tilelang_ir.py $<TARGET_FILE:gtsim_ir> softmax)
    add_test(NAME tilelang_deepseek_v41_ir
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/deepseek_v41.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME tilelang_performance_fidelity
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/issue4_performance.py $<TARGET_FILE:gtsim_ir>)
    add_test(NAME architecture_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/architecture_cli.py
              $<TARGET_FILE:gtsim_gemm> $<TARGET_FILE:gtsim_fa3> ${CMAKE_CURRENT_SOURCE_DIR}/configs)
    add_test(NAME workload_profile_boundary
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_workload_profile.py)
    add_test(NAME v0_1_0_regression
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/run_reference.py
              --build-dir ${CMAKE_CURRENT_BINARY_DIR} --verify)
  endif()
endif()

install(TARGETS gtsim_core gtsim_gemm gtsim_fa3 gtsim_ir
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY configs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/gtsim/configs
  FILES_MATCHING PATTERN "device.cfg")
install(DIRECTORY include/ DESTINATION include/gtsim)
install(PROGRAMS scripts/gtsim_tilelang.py scripts/gtsim_launches.py scripts/gtsim_replay.py scripts/gtsim_region.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_ranges.py scripts/gtsim_scalar.py scripts/gtsim_cache.py scripts/gtsim_perf.py scripts/gtsim_templates.py scripts/gtsim_region_model.py scripts/gtsim_region_runtime.py scripts/gtsim_region_memory.py scripts/gtsim_region_tir.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_events.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_frontier.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_parameters.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_tile.py scripts/gtsim_tile_bundle.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(PROGRAMS scripts/gtsim_tile_export.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_pipeline.py scripts/gtsim_region_family.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(PROGRAMS scripts/gtsim_region_audit.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(PROGRAMS scripts/gtsim_region_report.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_native.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_aggregate.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_samples.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES scripts/gtsim_region_admission.py DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS gtsim_region_cache LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
