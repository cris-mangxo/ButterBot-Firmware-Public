file(GLOB_RECURSE LIBS "lib/*/src/**.cpp" "lib/*/src/**.c")

file(GLOB_RECURSE SOURCES
        "${CMAKE_CURRENT_SOURCE_DIR}/src/**.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/**.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/**.c"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/**.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*/**.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*/**.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*/**.c"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/*/**.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")

idf_component_register(SRCS ${SOURCES} ${LIBS} INCLUDE_DIRS "src")

option(BB_ESMX_PILOT "Build the experimental es-MX speech pilot" OFF)
option(BB_ESMX_JOKE_FALLBACK "Build the experimental es-MX Chiste fallback" OFF)
option(BB_ESMX_CLOCK_FALLBACK "Build the experimental es-MX Hora fallback" OFF)
option(BB_ESMX_CLOCK_ACOUSTIC "Include the locally supplied acoustic Hora fallback" OFF)
option(BB_ESMX_BUTTER_ACOUSTIC "Include the experimental acoustic Mantequilla fallback" OFF)
option(BB_ESMX_BUTTER_APP_EXPERIMENT "Enable the sealed Mantequilla profile in the compact robot app" OFF)
option(BB_ESMX_OPTIMIZED_APP "Enable the measured es-MX Butter and D6 acoustic profile" OFF)
if(BB_ESMX_OPTIMIZED_APP AND NOT BB_ESMX_BUTTER_APP_EXPERIMENT)
    message(FATAL_ERROR "The optimized es-MX app requires the sealed Mantequilla application profile")
endif()
option(BB_ESMX_BUTTER_WEAK_CONFLICT "Evaluate weak D6 conflicts for Mantequilla in the experimental validation profile" OFF)
if(BB_ESMX_BUTTER_APP_EXPERIMENT AND
   (NOT BB_ESMX_BUTTER_ACOUSTIC OR NOT BB_ESMX_CLOCK_FALLBACK OR NOT BB_ESMX_COMPACT_VOICE))
    message(FATAL_ERROR "BB_ESMX_BUTTER_APP_EXPERIMENT requires acoustic Mantequilla, Hora fallback and compact es-MX voice")
endif()
if(BB_ESMX_BUTTER_WEAK_CONFLICT)
    message(FATAL_ERROR "Do not select the weak conflict option directly. Use the sealed Mantequilla app profile")
endif()
if(BB_ESMX_BUTTER_ACOUSTIC AND NOT BB_ESMX_CLOCK_ACOUSTIC)
    message(FATAL_ERROR "BB_ESMX_BUTTER_ACOUSTIC requires the shared acoustic Hora decoder")
endif()
if(BB_ESMX_CLOCK_ACOUSTIC AND NOT BB_ESMX_JOKE_FALLBACK)
    message(FATAL_ERROR "BB_ESMX_CLOCK_ACOUSTIC requires BB_ESMX_JOKE_FALLBACK")
endif()
if(BB_ESMX_CLOCK_FALLBACK AND NOT BB_ESMX_JOKE_FALLBACK)
    message(FATAL_ERROR "BB_ESMX_CLOCK_FALLBACK requires the shared phoneme bank in BB_ESMX_JOKE_FALLBACK")
endif()
if(BB_ESMX_JOKE_FALLBACK AND NOT BB_ESMX_PILOT)
    message(FATAL_ERROR "BB_ESMX_JOKE_FALLBACK requires BB_ESMX_PILOT")
endif()
if(BB_ESMX_PILOT)
    foreach(header IN ITEMS pilot_model.h phrase_bank.h word_bank.h word_extra.h word_adapted.h
                            acoustic_dice.h consensus_acoustic_dice.h backup_acoustic_dice.h voice_data.h)
        if(NOT IS_ABSOLUTE "${BB_ESMX_ASSETS}" OR NOT EXISTS "${BB_ESMX_ASSETS}/${header}")
            message(FATAL_ERROR "Generate the local es-MX pilot assets and set BB_ESMX_ASSETS. Missing: ${header}")
        endif()
    endforeach()
    set(ESMX_EXPERIMENT "${CMAKE_CURRENT_SOURCE_DIR}/../experiments/esmx-compactas")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_PILOT)
    target_sources(${COMPONENT_LIB} PRIVATE
                   "${ESMX_EXPERIMENT}/guard/PhraseGate.cpp"
                   "${ESMX_EXPERIMENT}/autonomous/WordDice.cpp"
                   "${ESMX_EXPERIMENT}/autonomous/AcousticDice.cpp")
    target_include_directories(${COMPONENT_LIB} PRIVATE "${BB_ESMX_ASSETS}" "${ESMX_EXPERIMENT}/guard"
                               "${ESMX_EXPERIMENT}/autonomous" "${CMAKE_CURRENT_SOURCE_DIR}/src/Audio/EsMxKws")
endif()

if(BB_ESMX_JOKE_FALLBACK)
    foreach(header IN ITEMS student_bank.h joke_rule.h)
        if(NOT EXISTS "${BB_ESMX_ASSETS}/${header}")
            message(FATAL_ERROR "Generate the local es-MX Chiste assets. Missing: ${header}")
        endif()
    endforeach()
    set(ESMX_PHONEME "${CMAKE_CURRENT_SOURCE_DIR}/../experiments/esmx-pilot/phoneme_native")
    set(ESMX_JOKE_SOURCES "${ESMX_PHONEME}/Kernel.cpp" "${ESMX_PHONEME}/Alignment.cpp"
                         "${ESMX_PHONEME}/JokeGuard.cpp")
    if(BB_ESMX_CLOCK_FALLBACK)
        if(NOT EXISTS "${BB_ESMX_ASSETS}/clock_rule.h")
            message(FATAL_ERROR "Generate the local es-MX Hora asset clock_rule.h")
        endif()
        list(APPEND ESMX_JOKE_SOURCES "${ESMX_PHONEME}/ClockGuard.cpp")
        target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_CLOCK_FALLBACK)
    endif()
    target_sources(${COMPONENT_LIB} PRIVATE ${ESMX_JOKE_SOURCES})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_JOKE_FALLBACK)
    target_include_directories(${COMPONENT_LIB} PRIVATE "${ESMX_PHONEME}")
    set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/Audio/EsMxPilot/JokeFallback.cpp"
                        ${ESMX_JOKE_SOURCES} APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()

if(BB_ESMX_CLOCK_ACOUSTIC)
    foreach(input IN ITEMS BB_ESMX_SPHINX_LIBRARY BB_ESMX_SPHINX_INCLUDE BB_ESMX_SPHINX_GENERATED_INCLUDE
                           BB_ESMX_CLOCK_PACK)
        if(NOT IS_ABSOLUTE "${${input}}" OR NOT EXISTS "${${input}}")
            message(FATAL_ERROR "Missing absolute local path for ${input}")
        endif()
    endforeach()
    if(NOT EXISTS "${BB_ESMX_SPHINX_INCLUDE}/pocketsphinx.h" OR
       NOT EXISTS "${BB_ESMX_SPHINX_GENERATED_INCLUDE}/pocketsphinx/sphinx_config.h" OR
       NOT EXISTS "${BB_ESMX_CLOCK_PACK}/ClockModelAssets.h")
        message(FATAL_ERROR "Missing generated Hora model or PocketSphinx headers")
    endif()
    add_prebuilt_library(bb_esmx_pocketsphinx "${BB_ESMX_SPHINX_LIBRARY}")
    target_link_libraries(${COMPONENT_LIB} PRIVATE bb_esmx_pocketsphinx)
    target_link_options(${COMPONENT_LIB} INTERFACE "-Wl,-u,__wrap_longjmp")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_CLOCK_ACOUSTIC)
    target_include_directories(${COMPONENT_LIB} PRIVATE "${BB_ESMX_SPHINX_INCLUDE}"
                               "${BB_ESMX_SPHINX_GENERATED_INCLUDE}" "${BB_ESMX_CLOCK_PACK}")
    set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/Audio/EsMxPilot/ClockModelVfs.cpp"
                 APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()

if(BB_ESMX_BUTTER_ACOUSTIC)
    if(NOT IS_ABSOLUTE "${BB_ESMX_BUTTER_ASSETS}" OR
       NOT EXISTS "${BB_ESMX_BUTTER_ASSETS}/ButterModelAssets.h")
        message(FATAL_ERROR "Generate ButterModelAssets.h locally and set BB_ESMX_BUTTER_ASSETS")
    endif()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_BUTTER_ACOUSTIC)
    target_include_directories(${COMPONENT_LIB} PRIVATE "${BB_ESMX_BUTTER_ASSETS}")
endif()

if(BB_ESMX_BUTTER_APP_EXPERIMENT)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../experiments/esmx-pilot/butter_acoustic/app_profile.cmake")
endif()

if(BB_ESMX_OPTIMIZED_APP)
    set(BB_ESMX_D6_FULL_TARGET ON)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../experiments/esmx-pilot/dice_scope/target_profile.cmake")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_OPTIMIZED_APP
        BB_ESMX_BUTTER_SHARED_FRONTEND BB_ESMX_RELEASE_FSG_RESULTS)
endif()

option(BB_ESMX_QEMU_APP_REPLAY "Run a private PCM replay in the full robot app under QEMU" OFF)
if(BB_ESMX_QEMU_APP_REPLAY)
    if(NOT BB_ESMX_OPTIMIZED_APP OR NOT IS_ABSOLUTE "${BB_ESMX_QEMU_CASES}" OR
       NOT EXISTS "${BB_ESMX_QEMU_CASES}/ClockTargetCases.h")
        message(FATAL_ERROR "QEMU app replay needs the optimized app and a local ClockTargetCases.h")
    endif()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_QEMU_APP_REPLAY)
    target_include_directories(${COMPONENT_LIB} PRIVATE "${BB_ESMX_QEMU_CASES}")
    target_sources(${COMPONENT_LIB} PRIVATE "../experiments/esmx-pilot/app_target/AppReplay.cpp")
endif()

if(BB_ESMX_COMPACT_VOICE)
    if(NOT IS_ABSOLUTE "${BB_ESMX_COMPACT_VOICE_ASSETS}" OR
       NOT EXISTS "${BB_ESMX_COMPACT_VOICE_ASSETS}/compact_voice_bank.h")
        message(FATAL_ERROR "Generate compact_voice_bank.h locally and set BB_ESMX_COMPACT_VOICE_ASSETS")
    endif()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BB_ESMX_COMPACT_VOICE)
    target_include_directories(${COMPONENT_LIB} PRIVATE "${BB_ESMX_COMPACT_VOICE_ASSETS}")
endif()

spiffs_create_partition_image(storage ../spiffs FLASH_IN_PROJECT)

idf_build_get_property(BASEDIR PROJECT_DIR)
esptool_py_flash_to_partition(flash objdet ${BASEDIR}/models/objdet.tflite)
