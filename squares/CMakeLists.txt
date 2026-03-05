cmake_minimum_required(VERSION 3.20)
project(OpenGLTest)

set(CMAKE_CXX_STANDARD 20)

find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)

add_executable(OpenGLTest main.cpp)

target_link_libraries(OpenGLTest
    PRIVATE
    glfw
    glad::glad
    opengl32
)