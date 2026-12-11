cmake_minimum_required(VERSION 3.16)
project(FrameSpatialRuntime C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

# Include paths
set(OPENXR_INCLUDE "$ENV{OPENXR_INCLUDE}" CACHE PATH "Path to OpenXR include directory")
if(NOT OPENXR_INCLUDE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/openxr-sdk/include/openxr/openxr.h")
        set(OPENXR_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/openxr-sdk/include")
    endif()
endif()

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    /opt/steamvr/tools/hellovr_vulkan_linux/src/openvr/headers
)
if(OPENXR_INCLUDE)
    include_directories(${OPENXR_INCLUDE})
endif()

# Library paths
link_directories(
    /opt/steamvr/bin/linuxarm64
)

# Core Runtime Executable
add_executable(frame_spatial_runtime
    src/main.cpp
    src/dma_capture.cpp
    src/timed_stereo_capture.cpp
    src/v4l2_capture_clock.cpp
    src/overlay_renderer.cpp
    src/vk_detile.cpp
    src/depth_pipeline.cpp
    src/persistent_depth.cpp
    src/gpu_depth_pipeline.cpp
    src/vulkan_stereo_pipeline.cpp
)

set(IR_DOT_SOURCES
    src/ir_pair_capture.cpp src/ir_dot_pulse.cpp src/ir_dot_stereo.cpp src/ir_dot_refine.cpp
    src/plane_patches.cpp ../samples/hand-tracking/nirhands/src/geometry.cpp)
add_executable(frame_openxr_point_cloud
    src/openxr_point_cloud.cpp
    src/ir_model_depth_worker.cpp src/ir_dot_correct.cpp src/yaw_scan.cpp
    src/vulkan_guarded_stereo_pipeline.cpp
    src/cloud_worker.cpp
    src/tsdf_volume.cpp
    src/model_depth_pipeline.cpp src/model_temporal.cpp
    ${IR_DOT_SOURCES}
    src/dma_capture.cpp
    src/timed_stereo_capture.cpp
    src/v4l2_capture_clock.cpp
    src/vk_detile.cpp
    src/depth_pipeline.cpp
    src/persistent_depth.cpp
    src/vulkan_stereo_pipeline.cpp
)

set(STEREO_SHADER_NAMES stereo_census stereo_match stereo_filter stereo_support
    stereo_guarded_seed stereo_guarded_anchors stereo_guarded_masks stereo_guarded_arms stereo_guarded_match)
set(STEREO_SHADER_OUTPUTS)
foreach(SHADER_NAME IN LISTS STEREO_SHADER_NAMES)
    set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_NAME}.comp")
    set(SHADER_OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SHADER_OUTPUT}"
        COMMAND glslc -O "${SHADER_SOURCE}" -o "${SHADER_OUTPUT}"
        DEPENDS "${SHADER_SOURCE}"
        VERBATIM
    )
    list(APPEND STEREO_SHADER_OUTPUTS "${SHADER_OUTPUT}")
endforeach()
add_custom_target(stereo_shaders ALL DEPENDS ${STEREO_SHADER_OUTPUTS})
add_dependencies(frame_spatial_runtime stereo_shaders)

set(POINT_SHADER_OUTPUTS)
foreach(SHADER_FILE point_cloud.vert point_cloud.frag occlusion_demo.frag)
    set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_FILE}")
    set(SHADER_OUTPUT "${SHADER_SOURCE}.spv")
    add_custom_command(
        OUTPUT "${SHADER_OUTPUT}"
        COMMAND glslc -O "${SHADER_SOURCE}" -o "${SHADER_OUTPUT}"
        DEPENDS "${SHADER_SOURCE}"
        VERBATIM
    )
    list(APPEND POINT_SHADER_OUTPUTS "${SHADER_OUTPUT}")
endforeach()
add_custom_target(point_cloud_shaders ALL DEPENDS ${POINT_SHADER_OUTPUTS})
add_dependencies(frame_openxr_point_cloud stereo_shaders point_cloud_shaders)

target_link_libraries(frame_spatial_runtime
    PRIVATE
    OpenMP::OpenMP_CXX
    openvr_api
    pthread
    m
    vulkan
)

target_include_directories(frame_openxr_point_cloud PRIVATE ../samples/hand-tracking/nirhands/include)
target_link_libraries(frame_openxr_point_cloud
    PRIVATE
    OpenMP::OpenMP_CXX
    openxr_loader
    pthread
    m
    vulkan
)

target_compile_options(frame_spatial_runtime PRIVATE -O3 -Wall -Wextra)
target_compile_options(frame_openxr_point_cloud PRIVATE -O3 -Wall -Wextra)
set_target_properties(frame_spatial_runtime PROPERTIES
    BUILD_RPATH "/opt/steamvr/bin/linuxarm64"
    INSTALL_RPATH "/opt/steamvr/bin/linuxarm64"
)
set_target_properties(frame_openxr_point_cloud PROPERTIES
    BUILD_RPATH "/opt/steamvr/bin/linuxarm64"
    INSTALL_RPATH "/opt/steamvr/bin/linuxarm64"
)

set(MNN_PREFIX "$ENV{HOME}/.local/frame-mnn" CACHE PATH "MNN Vulkan install prefix")
if(EXISTS "${MNN_PREFIX}/include/MNN/Interpreter.hpp")
    target_compile_definitions(frame_spatial_runtime PRIVATE FRAME_WITH_MNN)
    target_include_directories(frame_spatial_runtime PRIVATE "${MNN_PREFIX}/include")
    target_link_directories(frame_spatial_runtime PRIVATE "${MNN_PREFIX}/lib")
    target_link_libraries(frame_spatial_runtime PRIVATE MNN)
    set_property(TARGET frame_spatial_runtime APPEND PROPERTY BUILD_RPATH "${MNN_PREFIX}/lib")
    set_property(TARGET frame_spatial_runtime APPEND PROPERTY INSTALL_RPATH "${MNN_PREFIX}/lib")
endif()

add_library(frame_openxr_occlusion SHARED
    src/openxr_occlusion_layer.cpp src/occlusion_renderer.cpp src/cloud_worker.cpp src/model_depth_pipeline.cpp src/model_temporal.cpp
    ${IR_DOT_SOURCES} src/vulkan_guarded_stereo_pipeline.cpp
    src/dma_capture.cpp
    src/timed_stereo_capture.cpp
    src/v4l2_capture_clock.cpp src/vk_detile.cpp src/depth_pipeline.cpp src/persistent_depth.cpp src/vulkan_stereo_pipeline.cpp)

add_executable(test_persistent_depth
    tools/test_persistent_depth.cpp
    src/persistent_depth.cpp)
target_include_directories(test_persistent_depth PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(test_persistent_depth PRIVATE -O3 -Wall -Wextra)
target_include_directories(frame_openxr_occlusion PRIVATE ../samples/hand-tracking/nirhands/include)
target_link_libraries(frame_openxr_occlusion PRIVATE OpenMP::OpenMP_CXX pthread m vulkan)
target_compile_options(frame_openxr_occlusion PRIVATE -O3 -Wall -Wextra -fvisibility=hidden)
set(OCCLUSION_SHADER_OUTPUTS)
foreach(SHADER_FILE occlusion.vert occlusion.frag)
    set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_FILE}")
    set(SHADER_OUTPUT "${SHADER_SOURCE}.spv")
    add_custom_command(OUTPUT "${SHADER_OUTPUT}"
        COMMAND glslc -O "${SHADER_SOURCE}" -o "${SHADER_OUTPUT}"
        DEPENDS "${SHADER_SOURCE}" VERBATIM)
    list(APPEND OCCLUSION_SHADER_OUTPUTS "${SHADER_OUTPUT}")
endforeach()
add_custom_target(occlusion_shaders DEPENDS ${OCCLUSION_SHADER_OUTPUTS})
add_dependencies(frame_openxr_occlusion stereo_shaders occlusion_shaders)

set_target_properties(frame_openxr_occlusion PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin")

add_executable(test_model_depth_geometry tools/test_model_depth_geometry.cpp)
add_executable(test_meshing_pipeline tools/test_meshing_pipeline.cpp)
target_compile_options(test_meshing_pipeline PRIVATE -O3 -Wall -Wextra -UNDEBUG)
target_link_libraries(test_meshing_pipeline PRIVATE OpenMP::OpenMP_CXX)
add_executable(benchmark_depth_processing tools/benchmark_depth_processing.cpp src/tsdf_volume.cpp)
target_compile_options(benchmark_depth_processing PRIVATE -O3 -Wall -Wextra)
target_link_libraries(benchmark_depth_processing PRIVATE OpenMP::OpenMP_CXX)
add_executable(test_plane_patches tools/test_plane_patches.cpp src/plane_patches.cpp)
target_include_directories(test_plane_patches PRIVATE include)
target_compile_options(test_plane_patches PRIVATE -O3 -Wall -Wextra)
add_executable(replay_plane_patches tools/replay_plane_patches.cpp src/plane_patches.cpp)
target_include_directories(replay_plane_patches PRIVATE include)
target_compile_options(replay_plane_patches PRIVATE -O3 -Wall -Wextra)
add_executable(replay_room_tsdf tools/replay_room_tsdf.cpp src/tsdf_volume.cpp)
target_include_directories(replay_room_tsdf PRIVATE include)
target_link_libraries(replay_room_tsdf PRIVATE OpenMP::OpenMP_CXX)
target_compile_options(test_model_depth_geometry PRIVATE -O3 -Wall -Wextra)
add_executable(test_model_depth_pipeline tools/test_model_depth_pipeline.cpp src/model_depth_pipeline.cpp src/model_temporal.cpp src/vulkan_stereo_pipeline.cpp)
target_compile_options(test_model_depth_pipeline PRIVATE -O3 -Wall -Wextra)
target_link_libraries(test_model_depth_pipeline PRIVATE pthread vulkan)
add_dependencies(test_model_depth_pipeline stereo_shaders)

# The standalone runtime build also needs the native learned-depth worker.
if(NOT TARGET frame_depth_worker)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_BINARY_DIR}/native-host")
endif()
add_dependencies(frame_openxr_point_cloud frame_depth_worker)
add_dependencies(frame_spatial_runtime frame_depth_worker)

set_target_properties(frame_depth_worker PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(frame_hand_viewer tools/frame_hand_viewer.cpp src/hand_viewer_xr.cpp
    src/dma_capture.cpp src/timed_stereo_capture.cpp src/v4l2_capture_clock.cpp
    src/vk_detile.cpp src/depth_pipeline.cpp)
target_include_directories(frame_hand_viewer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/mercury/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../hexecutor/include
)
target_link_libraries(frame_hand_viewer PRIVATE hand_tracking_host mercury_executor_networks OpenMP::OpenMP_CXX openxr_loader pthread vulkan)
target_compile_options(frame_hand_viewer PRIVATE -O3 -Wall -Wextra)
set_target_properties(frame_hand_viewer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set_property(TARGET frame_hand_viewer PROPERTY BUILD_RPATH "/opt/steamvr/bin/linuxarm64")

add_executable(frame_yaw_viewer tools/frame_yaw_viewer.cpp src/yaw_scan.cpp src/rig_calibration.cpp src/hand_viewer_xr.cpp
    src/ir_pair_capture.cpp src/v4l2_capture_clock.cpp src/dma_capture.cpp src/timed_stereo_capture.cpp
    src/vk_detile.cpp src/depth_pipeline.cpp ../samples/hand-tracking/nirhands/src/geometry.cpp)
target_include_directories(frame_yaw_viewer PRIVATE ../samples/hand-tracking/nirhands/include)
target_link_libraries(frame_yaw_viewer PRIVATE OpenMP::OpenMP_CXX openxr_loader pthread vulkan)
target_compile_options(frame_yaw_viewer PRIVATE -O3 -Wall -Wextra -ffp-contract=off)
set_target_properties(frame_yaw_viewer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin" BUILD_RPATH "/opt/steamvr/bin/linuxarm64")

add_executable(replay_ir_motion_yaw tools/replay_ir_motion_yaw.cpp)
target_compile_options(replay_ir_motion_yaw PRIVATE -O3 -Wall -Wextra -ffp-contract=off)
target_link_libraries(replay_ir_motion_yaw PRIVATE OpenMP::OpenMP_CXX)

add_executable(fit_yaw_scan tools/fit_yaw_scan.cpp src/yaw_scan.cpp ../samples/hand-tracking/nirhands/src/geometry.cpp)
target_include_directories(fit_yaw_scan PRIVATE ../samples/hand-tracking/nirhands/include)
target_compile_options(fit_yaw_scan PRIVATE -O3 -Wall -Wextra -ffp-contract=off)
set_target_properties(fit_yaw_scan PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set_target_properties(replay_ir_motion_yaw PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

find_program(GLSLC glslc)
find_program(GLSLANG_VALIDATOR glslangValidator)
set(HAND_SHADER_OUTPUTS)
foreach(SHADER_FILE hand_joints.vert hand_joints.frag hand_mesh.vert hand_mesh.frag)
    set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${SHADER_FILE}")
    set(SHADER_OUTPUT "${SHADER_SOURCE}.spv")
    if(GLSLC)
        add_custom_command(
            OUTPUT "${SHADER_OUTPUT}"
            COMMAND "${GLSLC}" -O "${SHADER_SOURCE}" -o "${SHADER_OUTPUT}"
            DEPENDS "${SHADER_SOURCE}"
            VERBATIM
        )
    elseif(GLSLANG_VALIDATOR)
        add_custom_command(
            OUTPUT "${SHADER_OUTPUT}"
            COMMAND "${GLSLANG_VALIDATOR}" -V "${SHADER_SOURCE}" -o "${SHADER_OUTPUT}"
            DEPENDS "${SHADER_SOURCE}"
            VERBATIM
        )
    endif()
    list(APPEND HAND_SHADER_OUTPUTS "${SHADER_OUTPUT}")
endforeach()
if(GLSLC OR GLSLANG_VALIDATOR)
    add_custom_target(hand_viewer_shaders ALL DEPENDS ${HAND_SHADER_OUTPUTS})
    add_dependencies(frame_hand_viewer hand_viewer_shaders)
    add_dependencies(frame_yaw_viewer hand_viewer_shaders)
endif()

set(NIR_ORT "$ENV{NIR_ORT}" CACHE PATH "Path to ONNX Runtime directory for NIR viewer")
if(NOT NIR_ORT)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/ort/onnxruntime-linux-aarch64-1.24.1")
        set(NIR_ORT "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/ort/onnxruntime-linux-aarch64-1.24.1")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/ort/onnxruntime-osx-arm64-1.24.1")
        set(NIR_ORT "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/ort/onnxruntime-osx-arm64-1.24.1")
    endif()
endif()

# Stereo NIR hand viewer: an OpenXR client that draws XR_EXT_hand_tracking joints. The NIR tracking itself runs in
# the SteamVR driver below.
add_executable(frame_nir_hand_viewer tools/frame_nir_hand_viewer.cpp src/hand_viewer_xr.cpp)
target_include_directories(frame_nir_hand_viewer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(frame_nir_hand_viewer PRIVATE openxr_loader pthread vulkan)
target_compile_options(frame_nir_hand_viewer PRIVATE -O3 -Wall -Wextra)
set_target_properties(frame_nir_hand_viewer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set_property(TARGET frame_nir_hand_viewer PROPERTY BUILD_RPATH "/opt/steamvr/bin/linuxarm64")
if(TARGET hand_viewer_shaders)
    add_dependencies(frame_nir_hand_viewer hand_viewer_shaders)
endif()

# SteamVR driver frame_nir_hands: NIR capture stream, CDSP/ONNX Runtime inference and tracking inside vrserver,
# published as hand skeletons (XR_EXT_hand_tracking). Output is a complete driver folder under the build directory.
set(OPENVR_INCLUDE "$ENV{OPENVR_INCLUDE}" CACHE PATH "Directory containing openvr_driver.h")
if(NOT OPENVR_INCLUDE)
    foreach(candidate "${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/.work/openvr/headers"
                      "/opt/steamvr/tools/hellovr_vulkan_linux/src/openvr/headers")
        if(NOT OPENVR_INCLUDE AND EXISTS "${candidate}/openvr_driver.h")
            set(OPENVR_INCLUDE "${candidate}")
        endif()
    endforeach()
endif()
if(NIR_ORT AND EXISTS "${NIR_ORT}/include/onnxruntime_cxx_api.h" AND OPENVR_INCLUDE AND EXISTS "${OPENVR_INCLUDE}/openvr_driver.h")
    set(NIR_DRIVER_DIR "${CMAKE_BINARY_DIR}/steamvr/frame_nir_hands")
    set_property(TARGET hexecutor_host PROPERTY POSITION_INDEPENDENT_CODE ON)
    add_library(driver_frame_nir_hands SHARED
        src/steamvr_nir_hands_driver.cpp
        src/nir_hand_engine.cpp
        ../samples/hand-tracking/nirhands/src/pipeline.cpp
        ../samples/hand-tracking/nirhands/src/skeleton.cpp
        ../samples/hand-tracking/nirhands/src/v12_temporal.cpp
        ../samples/hand-tracking/nirhands/src/geometry.cpp
        ../samples/hand-tracking/nirhands/src/geometry_ops.cpp
    )
    target_include_directories(driver_frame_nir_hands SYSTEM BEFORE PRIVATE ${OPENVR_INCLUDE})
    target_include_directories(driver_frame_nir_hands PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../samples/hand-tracking/nirhands/include
        ${CMAKE_CURRENT_SOURCE_DIR}/../hexecutor/include
        ${NIR_ORT}/include
    )
    target_link_directories(driver_frame_nir_hands PRIVATE ${NIR_ORT}/lib)
    target_link_libraries(driver_frame_nir_hands PRIVATE hexecutor_host nirhands_v12_heads onnxruntime OpenMP::OpenMP_CXX pthread)
    target_compile_options(driver_frame_nir_hands PRIVATE -O3 -Wall -Wextra -fvisibility=hidden)
    target_link_options(driver_frame_nir_hands PRIVATE -Wl,--no-undefined -Wl,--exclude-libs,ALL)
    set_target_properties(driver_frame_nir_hands PROPERTIES
        PREFIX ""
        LIBRARY_OUTPUT_DIRECTORY "${NIR_DRIVER_DIR}/bin/linuxarm64"
        BUILD_RPATH "${NIR_ORT}/lib"
        INSTALL_RPATH "${NIR_ORT}/lib")
    add_custom_command(TARGET driver_frame_nir_hands POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_CURRENT_SOURCE_DIR}/steamvr/frame_nir_hands" "${NIR_DRIVER_DIR}"
        VERBATIM)
endif()
