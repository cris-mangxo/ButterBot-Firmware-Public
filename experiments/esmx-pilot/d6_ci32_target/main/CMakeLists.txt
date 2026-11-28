get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
idf_component_register(
    SRCS "main.cpp" "${ROOT}/main/src/Audio/EsMxPilot/ClockModelVfs.cpp"
    REQUIRES esp_timer vfs mbedtls
    INCLUDE_DIRS "${ROOT}/main/src" "${BB_ESMX_CI32_INPUTS}"
        "${BB_ESMX_SPHINX_INCLUDE}" "${BB_ESMX_SPHINX_GENERATED_INCLUDE}"
)

foreach(var BB_ESMX_CI32_INPUTS BB_ESMX_SPHINX_INCLUDE BB_ESMX_SPHINX_GENERATED_INCLUDE)
    if(NOT IS_ABSOLUTE "${${var}}" OR NOT IS_DIRECTORY "${${var}}")
        message(FATAL_ERROR "Set ${var} to the local, pinned input directory")
    endif()
endforeach()
if(NOT EXISTS "${BB_ESMX_CI32_INPUTS}/ClockModelAssets.h" OR
   NOT EXISTS "${BB_ESMX_CI32_INPUTS}/Ci32Cases.h" OR
   NOT IS_ABSOLUTE "${BB_ESMX_SPHINX_LIBRARY}" OR NOT EXISTS "${BB_ESMX_SPHINX_LIBRARY}")
    message(FATAL_ERROR "The isolated CI32 benchmark requires the local model, cases and Xtensa library")
endif()

add_prebuilt_library(bb_ci32_sphinx "${BB_ESMX_SPHINX_LIBRARY}")
target_link_libraries(${COMPONENT_LIB} PRIVATE bb_ci32_sphinx)
target_link_options(${COMPONENT_LIB} INTERFACE "-Wl,-u,__wrap_longjmp")
target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_CLOCK_ACOUSTIC)
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)

option(BB_ESMX_CI32_TAIL_BENCH "Measure the terminal activity scan in the isolated benchmark" OFF)
if(BB_ESMX_CI32_TAIL_BENCH)
    if(NOT EXISTS "${BB_ESMX_CI32_INPUTS}/TailTargetCases.h")
        message(FATAL_ERROR "The isolated tail benchmark requires TailTargetCases.h")
    endif()
    target_sources(${COMPONENT_LIB} PRIVATE "TailActivity.cpp")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_CI32_TAIL_BENCH)
endif()

option(BB_ESMX_CI32_SCORE_BENCH "Check the fixed-point terminal score in the isolated benchmark" OFF)
if(BB_ESMX_CI32_SCORE_BENCH)
    if(NOT EXISTS "${BB_ESMX_CI32_INPUTS}/TailScoreCases.h")
        message(FATAL_ERROR "The isolated score benchmark requires TailScoreCases.h")
    endif()
    target_sources(${COMPONENT_LIB} PRIVATE "TailScore.cpp")
    target_include_directories(${COMPONENT_LIB} PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_CI32_SCORE_BENCH)
endif()
