cmake_minimum_required(VERSION 3.16)
project(can_io LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(can_io
  src/rs03_frame.cpp
  src/socketcan_transport.cpp
  src/dm_serial_transport.cpp
  src/loopback_transport.cpp
  src/counting_transport.cpp
)
target_include_directories(can_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(UNIX)
  target_link_libraries(can_io PUBLIC pthread)
endif()
if(MSVC)
  target_compile_options(can_io PRIVATE /utf-8 /W3)
endif()

add_executable(can_selftest src/selftest.cpp)
target_link_libraries(can_selftest PRIVATE can_io)
if(MSVC)
  target_compile_options(can_selftest PRIVATE /utf-8 /W3)
endif()

enable_testing()
add_test(NAME can_selftest COMMAND can_selftest)

# 用法：
#   cmake -S . -B build && cmake --build build -j
#   ./build/can_selftest            # 编解码 + 协议 + 回环 + 计数（不需要硬件）
#   ./build/can_selftest --bus socketcan:can0   # 真总线冒烟
#   ctest --test-dir build --output-on-failure
