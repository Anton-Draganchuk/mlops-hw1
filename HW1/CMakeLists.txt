cmake_minimum_required(VERSION 3.15)
project(mlops_hw1_gauss LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_gauss src/gauss_module.cpp)

install(TARGETS _gauss
        LIBRARY DESTINATION mlops_hw1_gauss)