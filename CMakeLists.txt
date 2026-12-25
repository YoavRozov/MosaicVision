cmake_minimum_required(VERSION 3.20)

project(MosaicVision)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

add_executable(mosaic_vision
        src/Main.cpp
        src/Main.hpp
        src/infrastructure/BroadcastChannel.hpp
        src/infrastructure/Executor.hpp
        src/infrastructure/Signal.hpp
        src/infrastructure/ThreadUtils.hpp
        src/infrastructure/Worker.hpp
        src/stages/capture/CameraCapture.hpp
)

target_link_libraries(mosaic_vision PRIVATE ${OpenCV_LIBS} Threads::Threads)

target_include_directories(mosaic_vision PRIVATE src ${OpenCV_INCLUDE_DIRS})

include(CTest)
if(BUILD_TESTING)
    include(FetchContent)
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
        target_include_directories(${name} PRIVATE src)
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

    mosaic_add_tests(capture_tests
            tests/stages/capture/CameraCaptureTest.cpp
    )
    target_include_directories(capture_tests PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(capture_tests PRIVATE ${OpenCV_LIBS})
endif()
