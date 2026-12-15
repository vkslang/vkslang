add_slang_library(vkrt_demo_shaders
    ROOT "${CMAKE_CURRENT_SOURCE_DIR}/vkrt_demo"
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/vkrt_demo/demo.slang"
)
add_kernel(vkrt_demo_shaders demo_axpby)

add_executable(vkrt_demo vkrt_demo/demo.cpp)
target_compile_options(vkrt_demo PRIVATE ${_VKSLANG_WARN_FLAGS})
target_link_libraries(vkrt_demo PRIVATE vkslang::vkrt vkrt_demo_shaders)

add_executable(async_demo async_demo/demo.cpp)
target_compile_options(async_demo PRIVATE ${_VKSLANG_WARN_FLAGS})
target_link_libraries(async_demo PRIVATE vkslang::vkrt vkrt_demo_shaders)

add_slang_library(prime_bench_shaders
    ROOT "${CMAKE_CURRENT_SOURCE_DIR}/prime_bench"
    SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/prime_bench/prime_bench.slang"
)
add_kernel(prime_bench_shaders prime_search)

add_executable(prime_bench prime_bench/prime_bench.cpp)
target_compile_options(prime_bench PRIVATE ${_VKSLANG_WARN_FLAGS})
target_link_libraries(prime_bench PRIVATE vkslang::vkrt prime_bench_shaders)

if(VKSLANG_BUILD_STREAM)
    add_executable(vkstream_demo vkstream_demo/demo.cpp)
    target_compile_options(vkstream_demo PRIVATE ${_VKSLANG_WARN_FLAGS})
    target_link_libraries(vkstream_demo PRIVATE vkslang::vkstream)
endif()
