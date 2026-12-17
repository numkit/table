cmake_minimum_required(VERSION 3.20)
project(numkit_table VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Google Highway SIMD acceleration" ON)
option(NUMKIT_WITH_THREADS "Enable multi-threaded parallel execution" ON)
option(NUMKIT_BUILD_TESTS "Build GoogleTest suite" ON)
option(NUMKIT_TABLE_BUILD_TESTS "Build numkit_table C++ unit tests" ON)

include(FetchContent)

if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/keel/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_KEEL
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../../keelcpp/keel" CACHE PATH "")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/keel/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_KEEL
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/keel" CACHE PATH "")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt")
        set(FETCHCONTENT_SOURCE_DIR_KEEL
            "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "")
    endif()
endif()

if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

set(KEEL_BUILD_TESTS OFF CACHE BOOL "" FORCE)

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    FetchContent_Declare(keel GIT_REPOSITORY https://github.com/keelcpp/keel.git GIT_TAG a8ebd5a702e0f8070d856fc60d362fe210548ed9)
    FetchContent_MakeAvailable(keel)
endif()

add_library(numkit_table STATIC
    src/categorical_class.cpp
    src/categorical_ops.cpp
    src/table_ctor.cpp
    src/table_display.cpp
    src/table_index.cpp
    src/table_methods.cpp
    src/table_group_ops.cpp
    src/table_convert_vars.cpp
    src/table_reshape.cpp
    src/table_join_sync.cpp
    src/table_timetable.cpp
    src/table_apply.cpp
    src/module.cpp
)
add_library(numkit::table ALIAS numkit_table)

target_compile_definitions(numkit_table PUBLIC NUMKIT_TABLE_STATIC=1)

target_include_directories(numkit_table
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_table
    PUBLIC
        numkit_value
        numkit_sys
    PRIVATE
        keel::keel
)

if(MSVC)
    target_compile_options(numkit_table PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_table PRIVATE -Wall -Wextra -fPIC)
endif()

if(NUMKIT_TABLE_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_table_test tests/cpp_api_test.cpp)
    target_link_libraries(numkit_table_test PRIVATE numkit_table GTest::gtest_main)
    if(MSVC)
        target_compile_options(numkit_table_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_table_test COMMAND numkit_table_test)
endif()
