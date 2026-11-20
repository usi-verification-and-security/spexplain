cmake_minimum_required(VERSION 3.16)
project(XAI-SMT LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

option(ENABLE_MARABOU "Enable Marabou verifier" OFF)

# The floating-point type of the parameters of the networks, i.e. the precision in which the networks are executed
set(SPEXPLAIN_NETWORK_FLOAT float CACHE STRING "Floating-point type of the network parameters (float or double)")
set_property(CACHE SPEXPLAIN_NETWORK_FLOAT PROPERTY STRINGS float double)
if (NOT SPEXPLAIN_NETWORK_FLOAT MATCHES "^(float|double)$")
    message(FATAL_ERROR "SPEXPLAIN_NETWORK_FLOAT must be float or double, got: ${SPEXPLAIN_NETWORK_FLOAT}")
endif()

include(FetchContent)

# Git revisions (branches, tags or commits) of the dependencies
set(OPENSMT_GIT_TAG origin/spexplain CACHE STRING "Git revision of OpenSMT")
set(MARABOU_GIT_TAG origin/spexplain CACHE STRING "Git revision of Marabou")

# A shallow clone is not possible with a commit
function(git_shallow git_tag var)
    if (git_tag MATCHES "^[0-9a-f]+$")
        set(${var} false PARENT_SCOPE)
    else()
        set(${var} true PARENT_SCOPE)
    endif()
endfunction()

# Find OpenSMT2
SET(OPENSMT_HOME CACHE STRING "OpenSMT installation directory")
# find_package(OpenSMT 2.6.0 EXACT CONFIG PATHS ${OPENSMT_HOME} NO_DEFAULT_PATH)

# if (OpenSMT_FOUND)
# else(OpenSMT_FOUND)
    git_shallow(${OPENSMT_GIT_TAG} OPENSMT_GIT_SHALLOW)
    FetchContent_Declare(
        OpenSMT
        GIT_REPOSITORY https://github.com/usi-verification-and-security/opensmt.git
        GIT_TAG ${OPENSMT_GIT_TAG}
        GIT_SHALLOW ${OPENSMT_GIT_SHALLOW}
        GIT_PROGRESS true
    )
    set(BUILD_EXECUTABLES OFF CACHE INTERNAL "")
    set(BUILD_SHARED_LIBS OFF CACHE INTERNAL "")
    set(BUILD_STATIC_LIBS ON CACHE INTERNAL "")
    set(PACKAGE_TESTS OFF CACHE INTERNAL "")
    message("Getting OpenSMT...")
    FetchContent_MakeAvailable(OpenSMT)
    message("OpenSMT downloaded")
    add_library(OpenSMT::OpenSMT ALIAS OpenSMT-static)
# endif(OpenSMT_FOUND)

# if (NOT OpenSMT_FOUND)
    # target_compile_definitions(XAI-SMT PUBLIC OPENSMT_LOCAL_BUILD)
    #message("Directories:${opensmt_SOURCE_DIR}; ${opensmt_BINARY_DIR}")
    target_include_directories(OpenSMT-static PUBLIC
    ${opensmt_SOURCE_DIR}/src
    )
# endif()


if (ENABLE_MARABOU)
    git_shallow(${MARABOU_GIT_TAG} MARABOU_GIT_SHALLOW)
    FetchContent_Declare(
            Marabou
            # GIT_REPOSITORY https://github.com/NeuralNetworkVerification/Marabou.git
            # GIT_TAG 215828c64e624be7917e69e4e873c746d8df25a2
            GIT_REPOSITORY https://github.com/Tomaqa/Marabou.git
            GIT_TAG ${MARABOU_GIT_TAG}
            GIT_SHALLOW ${MARABOU_GIT_SHALLOW}
            GIT_PROGRESS true
        )
    FetchContent_MakeAvailable(Marabou)
    add_library(Marabou::Marabou ALIAS MarabouHelper)
    get_target_property(MARABOU_INCLUDE_DIRS MarabouHelper INCLUDE_DIRECTORIES)

    add_definitions(-DMARABOU)
endif()

# Protobuf, to load ONNX models
if (ENABLE_MARABOU)
    # Marabou links its own protobuf and the ONNX protocol code generated with it, which must be reused: two versions
    # cannot be linked together
    file(GLOB MARABOU_PROTOBUF_INCLUDE_DIR "${marabou_SOURCE_DIR}/tools/protobuf-*/installed/include")
    if (NOT MARABOU_PROTOBUF_INCLUDE_DIR)
        message(FATAL_ERROR "Could not find the protobuf of Marabou")
    endif()
else()
    # AUTO: the system protobuf if there is one, otherwise built from source
    # ON: always built from source
    # OFF: only the system protobuf
    set(FETCH_PROTOBUF AUTO CACHE STRING "Build protobuf from source: AUTO, ON or OFF")
    set_property(CACHE FETCH_PROTOBUF PROPERTY STRINGS AUTO ON OFF)

    if (NOT FETCH_PROTOBUF STREQUAL "ON")
        # Protobuf >= 22 ships a config package (and depends on abseil), older ones only the find module
        find_package(protobuf CONFIG QUIET)
        if (NOT protobuf_FOUND)
            find_package(Protobuf MODULE QUIET)
        endif()
    endif()

    if (protobuf_FOUND OR Protobuf_FOUND)
        message("Using the system protobuf")
    elseif (FETCH_PROTOBUF STREQUAL "OFF")
        message(FATAL_ERROR "Could not find protobuf (use -DCMAKE_PREFIX_PATH=<prefix>), and FETCH_PROTOBUF=OFF")
    else()
        # The last release that does not depend on abseil
        FetchContent_Declare(
            protobuf
            GIT_REPOSITORY https://github.com/protocolbuffers/protobuf.git
            GIT_TAG v3.21.12
            GIT_SHALLOW true
            GIT_PROGRESS true
        )
        set(protobuf_BUILD_TESTS OFF CACHE INTERNAL "")
        set(protobuf_BUILD_EXAMPLES OFF CACHE INTERNAL "")
        set(protobuf_INSTALL OFF CACHE INTERNAL "")
        set(protobuf_BUILD_SHARED_LIBS OFF CACHE INTERNAL "")
        set(protobuf_WITH_ZLIB OFF CACHE INTERNAL "")
        set(protobuf_BUILD_PROTOC_BINARIES ON CACHE INTERNAL "")
        message("Getting protobuf...")
        FetchContent_MakeAvailable(protobuf)
        message("protobuf downloaded")
    endif()

    if (TARGET protobuf::protoc)
        set(PROTOC_EXECUTABLE $<TARGET_FILE:protobuf::protoc>)
    elseif (Protobuf_PROTOC_EXECUTABLE)
        set(PROTOC_EXECUTABLE ${Protobuf_PROTOC_EXECUTABLE})
    else()
        message(FATAL_ERROR "Could not find protoc of the protobuf")
    endif()
endif()

set(SOURCE_DIR "${PROJECT_SOURCE_DIR}/src")

include_directories(${SOURCE_DIR})

add_subdirectory(${SOURCE_DIR})
