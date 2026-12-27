cmake_minimum_required(VERSION 3.20)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)  # downloaded files get the time of extraction
endif()

project(MosaicVision LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(WIN32)
    set(pipeline_default OFF)
else()
    set(pipeline_default ON)
endif()
option(MOSAIC_BUILD_PIPELINE "Build everything that needs OpenCV and NetworkTables (Linux only)" ${pipeline_default})
option(MOSAIC_WITH_NAPA "Allow the NAPA components. A program that contains them is covered by the GPL-3.0" ON)
set(MOSAIC_PIPELINE "${CMAKE_CURRENT_SOURCE_DIR}/config/pipeline.yaml" CACHE FILEPATH
        "The pipeline graph that mosaic_vision is generated from")

include(FetchContent)
include(CTest)
find_package(Threads REQUIRED)

if(MOSAIC_BUILD_PIPELINE)
    find_package(OpenCV 4.7 REQUIRED COMPONENTS core imgproc calib3d objdetect videoio)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    include(cmake/Ntcore.cmake)

    # Header-only. SOURCE_SUBDIR points nowhere on purpose: download it, but don't run its CMakeLists.txt.
    FetchContent_Declare(pfr
            URL https://github.com/boostorg/pfr/archive/refs/tags/boost-1.93.0.tar.gz
            URL_HASH SHA256=9826ee7ceb39a78d13ab0ca777b8526e2b2f5f830a25c5da28bbfcf83cb680df
            SOURCE_SUBDIR none
    )
    FetchContent_MakeAvailable(pfr)

    # Everything a pipeline program needs, whichever main.cpp it is built from.
    add_library(mosaic_pipeline INTERFACE)
    target_include_directories(mosaic_pipeline INTERFACE src)
    target_include_directories(mosaic_pipeline SYSTEM INTERFACE ${OpenCV_INCLUDE_DIRS} ${pfr_SOURCE_DIR}/include)
    target_link_libraries(mosaic_pipeline INTERFACE ${OpenCV_LIBS} mosaic::ntcore Threads::Threads)

    if(MOSAIC_WITH_NAPA)
        # Prefer a checkout next to this repository, otherwise download the same version.
        set(napa_checkout "${CMAKE_CURRENT_SOURCE_DIR}/../Thirdparty/NAPA")
        if(NOT FETCHCONTENT_SOURCE_DIR_NAPA AND EXISTS "${napa_checkout}/CMakeLists.txt")
            get_filename_component(FETCHCONTENT_SOURCE_DIR_NAPA "${napa_checkout}" ABSOLUTE)
        endif()
        FetchContent_Declare(napa
                GIT_REPOSITORY https://github.com/zwatx/NAPA.git
                GIT_TAG 0e8046a83dc29e0bfa90b82151c9b4aefa033d50 # v1.1.0
        )
        FetchContent_MakeAvailable(napa)
        message(STATUS "NAPA: ${napa_SOURCE_DIR}")
        target_link_libraries(mosaic_pipeline INTERFACE napa::napa)
    endif()

    set(generated_main "${CMAKE_CURRENT_BINARY_DIR}/generated/main.cpp")
    add_custom_command(OUTPUT "${generated_main}"
            COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_main.py"
                    "${MOSAIC_PIPELINE}" "${generated_main}"
            DEPENDS tools/generate_main.py "${MOSAIC_PIPELINE}"
            COMMENT "Generating main.cpp from ${MOSAIC_PIPELINE}"
            VERBATIM
    )
    add_executable(mosaic_vision "${generated_main}")
    target_link_libraries(mosaic_vision PRIVATE mosaic_pipeline)
endif()

if(BUILD_TESTING)
    FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.17.0
            GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(googletest)
    include(GoogleTest)

    function(mosaic_add_tests name)
        add_executable(${name} ${ARGN})
        target_include_directories(${name} PRIVATE src tests)
        target_link_libraries(${name} PRIVATE GTest::gtest_main Threads::Threads)
        if(MINGW)
            # Bundle the MinGW runtime needed by the test executable so CMake's
            # Google Test discovery can launch it even when the toolchain bin dir
            # is not on PATH.
            target_link_options(${name} PRIVATE -static-libgcc -static-libstdc++)
            get_filename_component(MINGW_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
            add_custom_command(TARGET ${name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/libwinpthread-1.dll"
                    "$<TARGET_FILE_DIR:${name}>"
            )
        endif()
        gtest_discover_tests(${name})
    endfunction()

    # No OpenCV needed, so these build and run anywhere.
    mosaic_add_tests(infrastructure_tests
            tests/infrastructure/BroadcastChannelTest.cpp
            tests/infrastructure/ExecutorTest.cpp
            tests/infrastructure/WorkerTest.cpp
    )

    if(MOSAIC_BUILD_PIPELINE)
        mosaic_add_tests(capture_tests
                tests/stages/capture/CameraCaptureTest.cpp
        )
        target_link_libraries(capture_tests PRIVATE mosaic_pipeline)

        mosaic_add_tests(stage_tests
                tests/config/FieldLayoutTest.cpp
                tests/config/RuntimeConfigTest.cpp
                tests/network/HeadingTest.cpp
                tests/stages/detect/TagDetectorTest.cpp
                tests/stages/estimate/GyroRobotPoseEstimatorTest.cpp
                tests/stages/estimate/LutRobotPoseEstimatorTest.cpp
                tests/stages/estimate/LutTableTest.cpp
                tests/stages/estimate/RobotPoseEstimatorTest.cpp
                tests/stages/publish/PublisherTest.cpp
                tests/PipelineTest.cpp
        )
        target_link_libraries(stage_tests PRIVATE mosaic_pipeline)
        target_compile_definitions(stage_tests PRIVATE
                MOSAIC_WITH_NAPA=$<BOOL:${MOSAIC_WITH_NAPA}>
                MOSAIC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

        add_test(NAME generate_main_test
                COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/generate_main_test.py")

        # Keeps the handwritten reference compiling. The generator must reproduce it exactly (generate_main_test).
        if(MOSAIC_WITH_NAPA)
            add_executable(reference_main src/Main.cpp)
            target_link_libraries(reference_main PRIVATE mosaic_pipeline)
        endif()
    endif()
endif()
