cmake_minimum_required(VERSION 3.20)
project(single_file_mp LANGUAGES CXX)

set(ENTRY "" CACHE STRING "source file to build")
set(OUT   "a.out" CACHE STRING "output executable name")
if(NOT ENTRY)
  message(FATAL_ERROR "Pass -DENTRY=<file.cpp>")
endif()

# --- Boost.Multiprecision (Standalone) 헤더 타깃 ---
# external/boost-multiprecision 은 서브모듈(또는 다운로드) 위치
set(BOOST_MP_DIR "${CMAKE_SOURCE_DIR}/../external/multiprecision-Boost_1_89_0" CACHE PATH "multiprecision root")
add_library(Boost.MP.Headers INTERFACE)
target_include_directories(Boost.MP.Headers INTERFACE
  "${BOOST_MP_DIR}/include")
target_compile_definitions(Boost.MP.Headers INTERFACE BOOST_MP_STANDALONE)

# --- 단일 소스 실행파일 ---
add_executable(${OUT} ${ENTRY})

# C++20
set_property(TARGET ${OUT} PROPERTY CXX_STANDARD 20)
set_property(TARGET ${OUT} PROPERTY CXX_STANDARD_REQUIRED ON)

# 경고 옵션(GCC/Clang)
target_compile_options(${OUT} PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra>)

# Debug 구성에서 -O0 -g (단일 구성 제너레이터용)
target_compile_options(${OUT} PRIVATE $<$<CONFIG:Debug>:-O0 -g>)
target_link_options(${OUT}    PRIVATE $<$<CONFIG:Debug>:-g>)

# 실행파일에 Multiprecision 헤더 요구를 연결
target_link_libraries(${OUT} PRIVATE Boost.MP.Headers)

if(NOT EXISTS "${BOOST_MP_DIR}/include/boost/multiprecision/cpp_dec_float.hpp")
  message(FATAL_ERROR "BOOST_MP_DIR is wrong. Not found: ${BOOST_MP_DIR}/include/boost/multiprecision/cpp_dec_float.hpp")
endif()
