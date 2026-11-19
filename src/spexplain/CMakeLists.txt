add_library(spexplain OBJECT)

target_sources(spexplain
PRIVATE
    common/Bound.cpp
    common/Interval.cpp
    common/Print.cpp
    common/Rational.cpp
    network/Layer.cpp
    network/Network.cpp
    network/Dataset.cpp
    framework/Config.cpp
    framework/Framework.cpp
    framework/Parse.cpp
    framework/Preprocess.cpp
    framework/Print.cpp
    framework/Utils.cpp
    framework/expand/Expand.cpp
    framework/expand/strategy/Factory.cpp
    framework/expand/strategy/Strategy.cpp
    framework/expand/strategy/AbductiveStrategy.cpp
    framework/expand/strategy/TrialAndErrorStrategy.cpp
    framework/expand/strategy/UnsatCoreStrategy.cpp
    framework/expand/strategy/SliceStrategy.cpp
    framework/expand/strategy/opensmt/Strategy.cpp
    framework/expand/strategy/opensmt/UnsatCoreStrategy.cpp
    framework/expand/strategy/opensmt/InterpolationStrategy.cpp
    framework/explanation/ConjunctExplanation.cpp
    framework/explanation/Explanation.cpp
    framework/explanation/IntervalExplanation.cpp
    framework/explanation/PartialExplanation.cpp
    framework/explanation/VarBound.cpp
    framework/explanation/opensmt/FormulaExplanation.cpp
PUBLIC
)

target_include_directories(spexplain SYSTEM PUBLIC
    ${opensmt_SOURCE_DIR}/src
    ${GMP_INCLUDE_DIR}
)

if (ENABLE_MARABOU)
    target_include_directories(spexplain SYSTEM PUBLIC
        ${MARABOU_INCLUDE_DIRS}
    )
endif()

target_compile_definitions(spexplain PUBLIC
    SPEXPLAIN_NETWORK_FLOAT=${SPEXPLAIN_NETWORK_FLOAT}
)

target_compile_options(spexplain
PRIVATE
    -Wall -Wextra -pedantic -Wshadow
)

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
target_compile_options(spexplain
PRIVATE
    -Weffc++ -Wno-non-virtual-dtor -Wold-style-cast -Woverloaded-virtual -Wmissing-declarations
)
endif()

add_executable(spexplain-bin
    bin/main.cpp
    ${SOURCE_DIR}/verifiers/Verifier.cpp
    ${SOURCE_DIR}/verifiers/opensmt/OpenSMTVerifier.cpp
)

if (ENABLE_MARABOU)
    target_sources(spexplain-bin PUBLIC
        ${SOURCE_DIR}/verifiers/marabou/MarabouVerifier.cpp
    )
endif()

set_target_properties(spexplain-bin
PROPERTIES
    OUTPUT_NAME engine
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

target_link_libraries(spexplain-bin PUBLIC
    spexplain
    OpenSMT::OpenSMT
)

if (ENABLE_MARABOU)
    target_link_libraries(spexplain-bin PUBLIC
        MarabouHelper
    )
endif()
