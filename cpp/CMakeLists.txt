cmake_minimum_required(VERSION 3.16)
project(usv_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)

# nlohmann/json reads the parameter files. The release tarball holds just the headers, so it
# downloads quickly; the hash makes the build fail if the download is ever not what we expect.
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

add_library(usv_detector src/dsp.cpp src/detector.cpp src/params.cpp)
target_include_directories(usv_detector PUBLIC include)
target_link_libraries(usv_detector PRIVATE nlohmann_json::nlohmann_json)
target_compile_options(usv_detector PRIVATE -Wall -Wextra -Wpedantic -Werror)

# Command-line detector, used by the Python parity test and the benchmark script.
add_executable(usv_detect tools/usv_detect.cpp)
target_link_libraries(usv_detect PRIVATE usv_detector)
target_compile_options(usv_detect PRIVATE -Wall -Wextra -Wpedantic -Werror)

option(USV_BUILD_TESTS "Build the unit tests" ON)
if(USV_BUILD_TESTS)
  # GoogleTest is downloaded at configure time and built with the project, pinned to a release
  # tag, so nothing has to be installed system-wide.
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(usv_tests tests/test_dsp.cpp tests/test_detector.cpp tests/test_allocation.cpp tests/test_params.cpp)
  target_link_libraries(usv_tests PRIVATE usv_detector GTest::gtest_main)
  target_compile_options(usv_tests PRIVATE -Wall -Wextra -Werror)
  # Lets tests find files in the repository, such as default_params/.
  target_compile_definitions(usv_tests PRIVATE USV_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  include(GoogleTest)
  gtest_discover_tests(usv_tests)
endif()
