#define XR_USE_GRAPHICS_API_VULKAN
#define XR_USE_TIMESPEC
#include <time.h>
#include <vulkan/vulkan.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#include "hand_viewer_xr.hpp"
#include "hand_collision.hpp"
#include "hand_mesh.hpp"
#include "hand_pose_predictor.hpp"
#include "openxr_geometry.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using FrameSpatialCloud::Mat4;
void check(XrResult result, const char* operation) {
    if (XR_FAILED(result)) throw std::runtime_error(std::string(operation) + ": OpenXR " + std::to_string(result));
}
void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(operation) + ": Vulkan " + std::to_string(result));
}
template<class T> T proc(XrInstance instance, const char* name) {
    PFN_xrVoidFunction function = nullptr;
    check(xrGetInstanceProcAddr(instance,name,&function),name);
    return reinterpret_cast<T>(function);
}
std::vector<uint32_t> spirv(const std::string& name) {
    for (const std::string& path : {"shaders/"+name, "../shaders/"+name, "depth-runtime/shaders/"+name}) {
        std::ifstream file(path, std::ios::binary|std::ios::ate);
        if (!file) continue;
        const auto size = size_t(file.tellg());
        if (!size || size%4) break;
        std::vector<uint32_t> code(size/4);
        file.seekg(0); file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));
        if (file) return code;
    }
    throw std::runtime_error("missing shader "+name+" (build the viewer from depth-runtime/)");
}

struct Vertex { float position[3]; float normal[3]; uint32_t rgba; };
struct Push { float view_projection[16]; float eye[4]; };
struct MeshPush { float view_projection[16]; float eye[4]; float style[4]; };
static_assert(sizeof(MeshPush) == 96, "MeshPush must fit within 128-byte Vulkan push constant guarantee");
using Vec3 = std::array<float,3>;
Vec3 operator+(Vec3 a, Vec3 b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
Vec3 operator*(Vec3 a, float s) { return {a[0]*s,a[1]*s,a[2]*s}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
float length(Vec3 a) { return std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]); }
Vec3 rotate(const XrQuaternionf& q, Vec3 v) {
    const Vec3 u{q.x,q.y,q.z}; const Vec3 t=cross(u,v)*2.f;
    return v+t*q.w+cross(u,t);
}
uint32_t rgba(int r, int g, int b) { return uint32_t(r)|(uint32_t(g)<<8)|(uint32_t(b)<<16)|0xff000000u; }

constexpr float kPi=3.14159265358979323846f;
constexpr int kSphereStacks=6, kSphereSlices=10, kCylinderSides=8, kMaxHands=4;
constexpr int kBones[21][2]={{0,1},{1,2},{2,3},{3,4},{0,5},{5,6},{6,7},{7,8},{5,9},{9,10},{10,11},
    {11,12},{9,13},{13,14},{14,15},{15,16},{13,17},{0,17},{17,18},{18,19},{19,20}};
constexpr int kMercuryBones[25][2]={{1,0},{1,2},{2,3},{3,4},{4,5},
    {1,6},{6,7},{7,8},{8,9},{9,10},{1,11},{11,12},{12,13},{13,14},{14,15},
    {1,16},{16,17},{17,18},{18,19},{19,20},{1,21},{21,22},{22,23},{23,24},{24,25}};
// Unit sphere as a non-indexed triangle list (position == normal).
std::vector<Vec3> unitSphere() {
    std::vector<Vec3> out;
    auto point=[](int stack,int slice) {
        const float theta=kPi*stack/kSphereStacks, phi=2*kPi*slice/kSphereSlices;
        return Vec3{std::sin(theta)*std::cos(phi),std::cos(theta),std::sin(theta)*std::sin(phi)};
    };
    for (int stack=0;stack<kSphereStacks;++stack)
        for (int slice=0;slice<kSphereSlices;++slice) {
            const Vec3 a=point(stack,slice),b=point(stack+1,slice),c=point(stack+1,slice+1),d=point(stack,slice+1);
            if (stack>0) { out.push_back(a); out.push_back(b); out.push_back(d); }
            if (stack<kSphereStacks-1) { out.push_back(d); out.push_back(b); out.push_back(c); }
        }
    return out;
}
constexpr size_t kSphereVertices=size_t(kSphereSlices)*(kSphereStacks-1)*2*3;
constexpr size_t kCylinderVertices=size_t(kCylinderSides)*6;
constexpr size_t kVerticesPerHand=26*kSphereVertices+25*kCylinderVertices;
constexpr size_t kHudColumns=44, kHudLines=3;
constexpr size_t kHudVertices=12+kHudLines*kHudColumns*5*7*6;

std::array<uint8_t, 5> hudGlyph(char ch) {
    // 5x7 ASCII columns, as used by the diagnostic OpenVR HUD.
    constexpr std::array<uint8_t, 5> letters[]{
        {0x7C,0x12,0x11,0x12,0x7C}, {0x7F,0x49,0x49,0x49,0x36}, {0x3E,0x41,0x41,0x41,0x22},
        {0x7F,0x41,0x41,0x22,0x1C}, {0x7F,0x49,0x49,0x49,0x41}, {0x7F,0x09,0x09,0x09,0x01},
        {0x3E,0x41,0x49,0x49,0x7A}, {0x7F,0x08,0x08,0x08,0x7F}, {0x00,0x41,0x7F,0x41,0x00},
        {0x20,0x40,0x41,0x3F,0x01}, {0x7F,0x08,0x14,0x22,0x41}, {0x7F,0x40,0x40,0x40,0x40},
        {0x7F,0x02,0x0C,0x02,0x7F}, {0x7F,0x04,0x08,0x10,0x7F}, {0x3E,0x41,0x41,0x41,0x3E},
        {0x7F,0x09,0x09,0x09,0x06}, {0x3E,0x41,0x51,0x21,0x5E}, {0x7F,0x09,0x19,0x29,0x46},
        {0x46,0x49,0x49,0x49,0x31}, {0x01,0x01,0x7F,0x01,0x01}, {0x3F,0x40,0x40,0x40,0x3F},
        {0x1F,0x20,0x40,0x20,0x1F}, {0x3F,0x40,0x38,0x40,0x3F}, {0x63,0x14,0x08,0x14,0x63},
        {0x07,0x08,0x70,0x08,0x07}, {0x61,0x51,0x49,0x45,0x43}};
    constexpr std::array<uint8_t, 5> digits[]{
        {0x3E,0x51,0x49,0x45,0x3E}, {0x00,0x42,0x7F,0x40,0x00}, {0x42,0x61,0x51,0x49,0x46},
        {0x21,0x41,0x45,0x4B,0x31}, {0x18,0x14,0x12,0x7F,0x10}, {0x27,0x45,0x45,0x45,0x39},
        {0x3C,0x4A,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03}, {0x36,0x49,0x49,0x49,0x36},
        {0x06,0x49,0x49,0x29,0x1E}};
    if (ch>='A' && ch<='Z') return letters[ch-'A'];
    if (ch>='0' && ch<='9') return digits[ch-'0'];
    switch (ch) {
        case '+': return {0x08,0x08,0x3E,0x08,0x08};
        case '-': return {0x08,0x08,0x08,0x08,0x08};
        case '.': return {0,0x60,0x60,0,0};
        case '/': return {0x20,0x10,0x08,0x04,0x02};
        default: return {};
    }
}
}

struct HandViewerXr::Impl {
    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId system = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSpace local = XR_NULL_HANDLE, view = XR_NULL_HANDLE;
    XrSessionState state = XR_SESSION_STATE_UNKNOWN;
    XrEnvironmentBlendMode blend = XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND;
    PFN_xrConvertTimespecTimeToTimeKHR convertTime = nullptr;
    PFN_xrConvertTimeToTimespecTimeKHR convertTimeBack = nullptr;
    // XR_FB_display_refresh_rate (enabled only when a rate was requested).
    float wantedRate = 0;
    std::atomic<float> currentRate{0};
    uint64_t latchDelayNs = 0;  // setLatchDelay
    bool renderHidden = false;  // render while shouldRender is false (timing checks with nobody wearing the headset)
    PFN_xrEnumerateDisplayRefreshRatesFB enumerateRates = nullptr;
    PFN_xrGetDisplayRefreshRateFB getRate = nullptr;
    PFN_xrRequestDisplayRefreshRateFB requestRate = nullptr;
    // XR_EXT_hand_tracking (enabled only when requested).
    bool wantHands = false;
    bool wantButton = false;
    XrActionSet actionSet = XR_NULL_HANDLE;
    XrAction button = XR_NULL_HANDLE;
    bool handTracking = false;
    PFN_xrCreateHandTrackerEXT createHandTracker = nullptr;
    PFN_xrDestroyHandTrackerEXT destroyHandTracker = nullptr;
    PFN_xrLocateHandJointsEXT locateHandJoints = nullptr;
    std::array<XrHandTrackerEXT,2> handTrackers{XR_NULL_HANDLE, XR_NULL_HANDLE};  // left, right
    std::atomic<bool> running{false};  // also read by headPoseAt on the worker
    mutable std::mutex capturePoseMutex;
    uint64_t spaceChanges=0;
    XrTime localChangeTime=0;
    // Reprojected tracks drawn in the last frame, for display-rate smoothing (render thread only).
    struct ShownHand { int track=-1; bool seen=false; hand_prediction::DisplaySmoother smoother; };
    std::array<ShownHand,kMaxHands> shownHands{};
    uint64_t shownSpace=0;
    VkInstance vk_instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkFormat format = VK_FORMAT_UNDEFINED, depth_format = VK_FORMAT_D16_UNORM;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout mesh_layout = VK_NULL_HANDLE;
    VkPipeline mesh_depth_pipeline = VK_NULL_HANDLE;
    VkPipeline mesh_fill_pipeline = VK_NULL_HANDLE;
    VkPipeline mesh_outline_pipeline = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    struct Eye {
        XrSwapchain swapchain = XR_NULL_HANDLE;
        uint32_t width = 0, height = 0;
        std::vector<XrSwapchainImageVulkan2KHR> images;
        std::vector<VkImageView> views;
        std::vector<VkFramebuffer> framebuffers;
        VkImage depth = VK_NULL_HANDLE;
        VkDeviceMemory depth_memory = VK_NULL_HANDLE;
        VkImageView depth_view = VK_NULL_HANDLE;
    };
    std::array<Eye,2> eyes;
    // Two frames in flight: the CPU never waits for the frame it just submitted.
    struct InFlight {
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkBuffer vertices = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        Vertex* mapped = nullptr;
        VkBuffer mesh_vertices = VK_NULL_HANDLE;
        VkDeviceMemory mesh_vertex_memory = VK_NULL_HANDLE;
        Vertex* mesh_vertex_mapped = nullptr;
        size_t mesh_vertex_capacity = 0;
        VkBuffer mesh_indices = VK_NULL_HANDLE;
        VkDeviceMemory mesh_index_memory = VK_NULL_HANDLE;
        uint32_t* mesh_index_mapped = nullptr;
        size_t mesh_index_capacity = 0;
    };
    std::array<InFlight,2> in_flight;
    std::vector<Vec3> sphere = unitSphere();
    std::array<hand_mesh::HandMeshTemplate, 2> hand_templates{};
    std::array<bool, 2> custom_templates{false, false};
    hand_mesh::SkinnedHandMesh scratch_mesh{};
    uint64_t frames = 0;

    ~Impl() {
        if (device) vkDeviceWaitIdle(device);
        for (auto& f : in_flight) {
            if (f.mesh_index_mapped) vkUnmapMemory(device,f.mesh_index_memory);
            if (f.mesh_indices) vkDestroyBuffer(device,f.mesh_indices,nullptr);
            if (f.mesh_index_memory) vkFreeMemory(device,f.mesh_index_memory,nullptr);
            if (f.mesh_vertex_mapped) vkUnmapMemory(device,f.mesh_vertex_memory);
            if (f.mesh_vertices) vkDestroyBuffer(device,f.mesh_vertices,nullptr);
            if (f.mesh_vertex_memory) vkFreeMemory(device,f.mesh_vertex_memory,nullptr);
            if (f.mapped) vkUnmapMemory(device,f.memory);
            if (f.vertices) vkDestroyBuffer(device,f.vertices,nullptr);
            if (f.memory) vkFreeMemory(device,f.memory,nullptr);
            if (f.fence) vkDestroyFence(device,f.fence,nullptr);
        }
        if (pool) vkDestroyCommandPool(device,pool,nullptr);
        for (auto& eye : eyes) {
            for (auto framebuffer : eye.framebuffers) vkDestroyFramebuffer(device,framebuffer,nullptr);
            for (auto image_view : eye.views) vkDestroyImageView(device,image_view,nullptr);
            if (eye.depth_view) vkDestroyImageView(device,eye.depth_view,nullptr);
            if (eye.depth) vkDestroyImage(device,eye.depth,nullptr);
            if (eye.depth_memory) vkFreeMemory(device,eye.depth_memory,nullptr);
            if (eye.swapchain) xrDestroySwapchain(eye.swapchain);
        }
        if (mesh_outline_pipeline) vkDestroyPipeline(device,mesh_outline_pipeline,nullptr);
        if (mesh_fill_pipeline) vkDestroyPipeline(device,mesh_fill_pipeline,nullptr);
        if (mesh_depth_pipeline) vkDestroyPipeline(device,mesh_depth_pipeline,nullptr);
        if (mesh_layout) vkDestroyPipelineLayout(device,mesh_layout,nullptr);
        if (pipeline) vkDestroyPipeline(device,pipeline,nullptr);
        if (layout) vkDestroyPipelineLayout(device,layout,nullptr);
        if (render_pass) vkDestroyRenderPass(device,render_pass,nullptr);
        for (auto tracker : handTrackers) if (tracker && destroyHandTracker) destroyHandTracker(tracker);
        if (view) xrDestroySpace(view);
        if (local) xrDestroySpace(local);
        if (session) xrDestroySession(session);
        if (device) vkDestroyDevice(device,nullptr);
        if (vk_instance) vkDestroyInstance(vk_instance,nullptr);
        if (instance) xrDestroyInstance(instance);
    }
    uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags flags) const {
        VkPhysicalDeviceMemoryProperties properties{}; vkGetPhysicalDeviceMemoryProperties(physical,&properties);
        for (uint32_t i=0;i<properties.memoryTypeCount;++i)
            if ((bits&(1u<<i)) && (properties.memoryTypes[i].propertyFlags&flags)==flags) return i;
        throw std::runtime_error("no suitable Vulkan memory type");
    }
    void createInstance(const char* appName) {
        uint32_t count=0;
        check(xrEnumerateInstanceExtensionProperties(nullptr,0,&count,nullptr),"xrEnumerateInstanceExtensionProperties");
        std::vector<XrExtensionProperties> available(count,{XR_TYPE_EXTENSION_PROPERTIES});
        check(xrEnumerateInstanceExtensionProperties(nullptr,count,&count,available.data()),"xrEnumerateInstanceExtensionProperties");
        auto has=[&](const char* name) {
            return std::any_of(available.begin(),available.end(),[&](const auto& e) { return !std::strcmp(e.extensionName,name); });
        };
        std::vector<const char*> extensions{XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME};
        const bool timespec=has(XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME);
        if (timespec) extensions.push_back(XR_KHR_CONVERT_TIMESPEC_TIME_EXTENSION_NAME);
        const bool refresh=wantedRate>0 && has(XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
        if (refresh) extensions.push_back(XR_FB_DISPLAY_REFRESH_RATE_EXTENSION_NAME);
        else if (wantedRate>0) std::cerr << "[Hand OpenXR] XR_FB_display_refresh_rate unavailable; keeping the runtime's refresh rate\n";
        const bool hands=wantHands && has(XR_EXT_HAND_TRACKING_EXTENSION_NAME);
        if (hands) extensions.push_back(XR_EXT_HAND_TRACKING_EXTENSION_NAME);
        else if (wantHands) std::cerr << "[Hand OpenXR] XR_EXT_hand_tracking unavailable\n";
        XrInstanceCreateInfo info{XR_TYPE_INSTANCE_CREATE_INFO};
        std::strncpy(info.applicationInfo.applicationName,appName,sizeof(info.applicationInfo.applicationName)-1);
        info.applicationInfo.apiVersion = XR_MAKE_VERSION(1,0,0);
        info.enabledExtensionCount = uint32_t(extensions.size()); info.enabledExtensionNames = extensions.data();
        check(xrCreateInstance(&info,&instance),"xrCreateInstance");
        if (timespec) {
            convertTime=proc<PFN_xrConvertTimespecTimeToTimeKHR>(instance,"xrConvertTimespecTimeToTimeKHR");
            convertTimeBack=proc<PFN_xrConvertTimeToTimespecTimeKHR>(instance,"xrConvertTimeToTimespecTimeKHR");
        } else std::cerr << "[Hand OpenXR] XR_KHR_convert_timespec_time unavailable; joints follow the head\n";
        if (refresh) {
            enumerateRates=proc<PFN_xrEnumerateDisplayRefreshRatesFB>(instance,"xrEnumerateDisplayRefreshRatesFB");
            getRate=proc<PFN_xrGetDisplayRefreshRateFB>(instance,"xrGetDisplayRefreshRateFB");
            requestRate=proc<PFN_xrRequestDisplayRefreshRateFB>(instance,"xrRequestDisplayRefreshRateFB");
        }
        XrSystemGetInfo get{XR_TYPE_SYSTEM_GET_INFO}; get.formFactor=XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        check(xrGetSystem(instance,&get,&system),"xrGetSystem");
        if (hands) {
            XrSystemHandTrackingPropertiesEXT handProperties{XR_TYPE_SYSTEM_HAND_TRACKING_PROPERTIES_EXT};
            XrSystemProperties properties{XR_TYPE_SYSTEM_PROPERTIES}; properties.next=&handProperties;
            check(xrGetSystemProperties(instance,system,&properties),"xrGetSystemProperties");
            handTracking=handProperties.supportsHandTracking==XR_TRUE;
            if (handTracking) {
                createHandTracker=proc<PFN_xrCreateHandTrackerEXT>(instance,"xrCreateHandTrackerEXT");
                destroyHandTracker=proc<PFN_xrDestroyHandTrackerEXT>(instance,"xrDestroyHandTrackerEXT");
                locateHandJoints=proc<PFN_xrLocateHandJointsEXT>(instance,"xrLocateHandJointsEXT");
            } else std::cerr << "[Hand OpenXR] the system does not support hand tracking\n";
        }
    }
    void createDevice(const char* appName) {
        XrGraphicsRequirementsVulkan2KHR requirements{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
        check(proc<PFN_xrGetVulkanGraphicsRequirements2KHR>(instance,"xrGetVulkanGraphicsRequirements2KHR")(
            instance,system,&requirements),"xrGetVulkanGraphicsRequirements2KHR");
        const auto vkVersion=[](XrVersion v) { return VK_MAKE_API_VERSION(0,XR_VERSION_MAJOR(v),XR_VERSION_MINOR(v),XR_VERSION_PATCH(v)); };
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName=appName;
        app.apiVersion=std::max(vkVersion(requirements.minApiVersionSupported),std::min(VK_API_VERSION_1_1,vkVersion(requirements.maxApiVersionSupported)));
        VkInstanceCreateInfo vi{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; vi.pApplicationInfo=&app;
        XrVulkanInstanceCreateInfoKHR xvi{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
        xvi.systemId=system; xvi.pfnGetInstanceProcAddr=vkGetInstanceProcAddr; xvi.vulkanCreateInfo=&vi;
        VkResult result=VK_SUCCESS;
        check(proc<PFN_xrCreateVulkanInstanceKHR>(instance,"xrCreateVulkanInstanceKHR")(instance,&xvi,&vk_instance,&result),"xrCreateVulkanInstanceKHR");
        check(result,"vkCreateInstance");
        XrVulkanGraphicsDeviceGetInfoKHR gpu{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
        gpu.systemId=system; gpu.vulkanInstance=vk_instance;
        check(proc<PFN_xrGetVulkanGraphicsDevice2KHR>(instance,"xrGetVulkanGraphicsDevice2KHR")(instance,&gpu,&physical),"xrGetVulkanGraphicsDevice2KHR");
        uint32_t count=0; vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count); vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,families.data());
        auto found=std::find_if(families.begin(),families.end(),[](const auto& p) { return p.queueFlags&VK_QUEUE_GRAPHICS_BIT; });
        if (found==families.end()) throw std::runtime_error("no Vulkan graphics queue");
        family=uint32_t(found-families.begin());
        const float priority=1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi;
        XrVulkanDeviceCreateInfoKHR xd{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
        xd.systemId=system; xd.pfnGetInstanceProcAddr=vkGetInstanceProcAddr; xd.vulkanPhysicalDevice=physical; xd.vulkanCreateInfo=&di;
        check(proc<PFN_xrCreateVulkanDeviceKHR>(instance,"xrCreateVulkanDeviceKHR")(instance,&xd,&device,&result),"xrCreateVulkanDeviceKHR");
        check(result,"vkCreateDevice"); vkGetDeviceQueue(device,family,0,&queue);
    }
    void createButton() {
        XrActionSetCreateInfo set{XR_TYPE_ACTION_SET_CREATE_INFO};
        std::strcpy(set.actionSetName,"viewer"); std::strcpy(set.localizedActionSetName,"Viewer");
        check(xrCreateActionSet(instance,&set,&actionSet),"xrCreateActionSet");
        XrActionCreateInfo action{XR_TYPE_ACTION_CREATE_INFO};
        action.actionType=XR_ACTION_TYPE_BOOLEAN_INPUT;
        std::strcpy(action.actionName,"continue"); std::strcpy(action.localizedActionName,"Continue");
        check(xrCreateAction(actionSet,&action,&button),"xrCreateAction");
        const std::array<std::array<const char*,2>,3> profiles{{
            {"/interaction_profiles/oculus/touch_controller","/user/hand/right/input/a/click"},
            {"/interaction_profiles/valve/index_controller","/user/hand/right/input/a/click"},
            {"/interaction_profiles/khr/simple_controller","/user/hand/right/input/select/click"}}};
        for (const auto& profile : profiles) {
            XrPath name=XR_NULL_PATH; XrActionSuggestedBinding binding{button,XR_NULL_PATH};
            check(xrStringToPath(instance,profile[0],&name),"xrStringToPath");
            check(xrStringToPath(instance,profile[1],&binding.binding),"xrStringToPath");
            XrInteractionProfileSuggestedBinding suggested{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
            suggested.interactionProfile=name; suggested.countSuggestedBindings=1; suggested.suggestedBindings=&binding;
            check(xrSuggestInteractionProfileBindings(instance,&suggested),"xrSuggestInteractionProfileBindings");
        }
        XrSessionActionSetsAttachInfo attach{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
        attach.countActionSets=1; attach.actionSets=&actionSet;
        check(xrAttachSessionActionSets(session,&attach),"xrAttachSessionActionSets");
    }
    bool buttonPressed() {
        if (!button || !running || state!=XR_SESSION_STATE_FOCUSED) return false;
        XrActiveActionSet active{actionSet,XR_NULL_PATH};
        XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO}; sync.countActiveActionSets=1; sync.activeActionSets=&active;
        if (xrSyncActions(session,&sync)!=XR_SUCCESS) return false;
        XrActionStateGetInfo get{XR_TYPE_ACTION_STATE_GET_INFO}; get.action=button;
        XrActionStateBoolean value{XR_TYPE_ACTION_STATE_BOOLEAN};
        check(xrGetActionStateBoolean(session,&get,&value),"xrGetActionStateBoolean");
        return value.isActive && value.changedSinceLastSync && value.currentState;
    }
    void createSession() {
        XrGraphicsBindingVulkan2KHR binding{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
        binding.instance=vk_instance; binding.physicalDevice=physical; binding.device=device; binding.queueFamilyIndex=family;
        XrSessionCreateInfo si{XR_TYPE_SESSION_CREATE_INFO}; si.next=&binding; si.systemId=system;
        check(xrCreateSession(instance,&si,&session),"xrCreateSession");
        XrReferenceSpaceCreateInfo sp{XR_TYPE_REFERENCE_SPACE_CREATE_INFO}; sp.poseInReferenceSpace.orientation.w=1;
        sp.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_LOCAL;
        check(xrCreateReferenceSpace(session,&sp,&local),"xrCreateReferenceSpace(LOCAL)");
        sp.referenceSpaceType=XR_REFERENCE_SPACE_TYPE_VIEW;
        check(xrCreateReferenceSpace(session,&sp,&view),"xrCreateReferenceSpace(VIEW)");
        if (wantButton) createButton();
        if (handTracking) {
            for (int h=0;h<2;++h) {
                XrHandTrackerCreateInfoEXT info{XR_TYPE_HAND_TRACKER_CREATE_INFO_EXT};
                info.hand=h ? XR_HAND_RIGHT_EXT : XR_HAND_LEFT_EXT; info.handJointSet=XR_HAND_JOINT_SET_DEFAULT_EXT;
                check(createHandTracker(session,&info,&handTrackers[size_t(h)]),"xrCreateHandTrackerEXT");
            }
        }
        uint32_t count=0;
        check(xrEnumerateEnvironmentBlendModes(instance,system,XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,0,&count,nullptr),"xrEnumerateEnvironmentBlendModes");
        std::vector<XrEnvironmentBlendMode> blends(count);
        check(xrEnumerateEnvironmentBlendModes(instance,system,XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,count,&count,blends.data()),"xrEnumerateEnvironmentBlendModes");
        // Frame keeps its color camera producer active for alpha-blend MR.
        if (std::find(blends.begin(),blends.end(),XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND)==blends.end())
            throw std::runtime_error("OpenXR alpha-blended passthrough is required");
        check(xrEnumerateSwapchainFormats(session,0,&count,nullptr),"xrEnumerateSwapchainFormats");
        std::vector<int64_t> formats(count); check(xrEnumerateSwapchainFormats(session,count,&count,formats.data()),"xrEnumerateSwapchainFormats");
        for (const auto candidate : {VK_FORMAT_R8G8B8A8_SRGB,VK_FORMAT_B8G8R8A8_SRGB,VK_FORMAT_R8G8B8A8_UNORM,VK_FORMAT_B8G8R8A8_UNORM})
            if (std::find(formats.begin(),formats.end(),candidate)!=formats.end()) { format=candidate; break; }
        if (format==VK_FORMAT_UNDEFINED) throw std::runtime_error("no RGBA8 OpenXR swapchain format");
    }
    void createRenderPass() {
        VkAttachmentDescription attachments[2]{};
        attachments[0].format=format; attachments[0].samples=VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR; attachments[0].storeOp=VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE; attachments[0].stencilStoreOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout=VK_IMAGE_LAYOUT_UNDEFINED; attachments[0].finalLayout=VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        attachments[1]=attachments[0]; attachments[1].format=depth_format; attachments[1].storeOp=VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].finalLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference color{0,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, depth{1,VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{}; subpass.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount=1; subpass.pColorAttachments=&color; subpass.pDepthStencilAttachment=&depth;
        VkSubpassDependency dependency{}; dependency.srcSubpass=VK_SUBPASS_EXTERNAL; dependency.dstSubpass=0;
        dependency.srcStageMask=dependency.dstStageMask=VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT|VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependency.srcAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependency.dstAccessMask=VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        info.attachmentCount=2; info.pAttachments=attachments; info.subpassCount=1; info.pSubpasses=&subpass;
        info.dependencyCount=1; info.pDependencies=&dependency;
        check(vkCreateRenderPass(device,&info,nullptr,&render_pass),"vkCreateRenderPass");
    }
    void createPipeline() {
        auto module=[&](const std::vector<uint32_t>& code) {
            VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize=code.size()*4; info.pCode=code.data();
            VkShaderModule result=VK_NULL_HANDLE; check(vkCreateShaderModule(device,&info,nullptr,&result),"vkCreateShaderModule");
            return result;
        };
        const VkShaderModule vertex=module(spirv("hand_joints.vert.spv")), fragment=module(spirv("hand_joints.frag.spv"));
        VkPipelineShaderStageCreateInfo stages[2]{{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT; stages[0].module=vertex; stages[0].pName="main";
        stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module=fragment; stages[1].pName="main";
        VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attributes[3]{
            {0,0,VK_FORMAT_R32G32B32_SFLOAT,uint32_t(offsetof(Vertex,position))},
            {1,0,VK_FORMAT_R32G32B32_SFLOAT,uint32_t(offsetof(Vertex,normal))},
            {2,0,VK_FORMAT_R8G8B8A8_UNORM,uint32_t(offsetof(Vertex,rgba))}};
        VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        input.vertexBindingDescriptionCount=1; input.pVertexBindingDescriptions=&binding;
        input.vertexAttributeDescriptionCount=3; input.pVertexAttributeDescriptions=attributes;
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount=1; viewport.scissorCount=1;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode=VK_POLYGON_MODE_FILL; raster.cullMode=VK_CULL_MODE_NONE; raster.lineWidth=1;
        VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable=VK_TRUE; depth.depthWriteEnable=VK_TRUE; depth.depthCompareOp=VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState attachment{};
        attachment.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blending.attachmentCount=1; blending.pAttachments=&attachment;
        const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount=2; dynamic.pDynamicStates=states;
        VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(Push)};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount=1; layout_info.pPushConstantRanges=&push;
        check(vkCreatePipelineLayout(device,&layout_info,nullptr,&layout),"vkCreatePipelineLayout");
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.stageCount=2; info.pStages=stages; info.pVertexInputState=&input; info.pInputAssemblyState=&assembly;
        info.pViewportState=&viewport; info.pRasterizationState=&raster; info.pMultisampleState=&multisample;
        info.pDepthStencilState=&depth; info.pColorBlendState=&blending; info.pDynamicState=&dynamic;
        info.layout=layout; info.renderPass=render_pass;
        const VkResult result=vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&info,nullptr,&pipeline);
        vkDestroyShaderModule(device,vertex,nullptr); vkDestroyShaderModule(device,fragment,nullptr);
        check(result,"vkCreateGraphicsPipelines");
        createMeshPipelines();
    }
    void createMeshPipelines() {
        std::vector<uint32_t> vert_code, frag_code;
        try {
            vert_code=spirv("hand_mesh.vert.spv");
            frag_code=spirv("hand_mesh.frag.spv");
        } catch (const std::exception& e) {
            std::cerr << "[Hand OpenXR] smooth hand mesh unavailable (" << e.what() << "); falling back to skeleton\n";
            return;
        }
        auto module=[&](const std::vector<uint32_t>& code) {
            VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            info.codeSize=code.size()*4; info.pCode=code.data();
            VkShaderModule result=VK_NULL_HANDLE; check(vkCreateShaderModule(device,&info,nullptr,&result),"vkCreateShaderModule");
            return result;
        };
        const VkShaderModule vertex=module(vert_code), fragment=module(frag_code);
        struct DestroyModules {
            VkDevice dev; VkShaderModule v, f;
            ~DestroyModules() {
                if (v) vkDestroyShaderModule(dev,v,nullptr);
                if (f) vkDestroyShaderModule(dev,f,nullptr);
            }
        } guard{device,vertex,fragment};

        VkPipelineShaderStageCreateInfo stages[2]{{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
        stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT; stages[0].module=vertex; stages[0].pName="main";
        stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module=fragment; stages[1].pName="main";
        VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attributes[3]{
            {0,0,VK_FORMAT_R32G32B32_SFLOAT,uint32_t(offsetof(Vertex,position))},
            {1,0,VK_FORMAT_R32G32B32_SFLOAT,uint32_t(offsetof(Vertex,normal))},
            {2,0,VK_FORMAT_R8G8B8A8_UNORM,uint32_t(offsetof(Vertex,rgba))}};
        VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        input.vertexBindingDescriptionCount=1; input.pVertexBindingDescriptions=&binding;
        input.vertexAttributeDescriptionCount=3; input.pVertexAttributeDescriptions=attributes;
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount=1; viewport.scissorCount=1;
        VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
        const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount=2; dynamic.pDynamicStates=states;

        VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,sizeof(MeshPush)};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount=1; layout_info.pPushConstantRanges=&push;
        check(vkCreatePipelineLayout(device,&layout_info,nullptr,&mesh_layout),"vkCreatePipelineLayout(mesh)");

        // Pass 1: front-face depth prepass (prevents self-overlapping translucency artifacts).
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode=VK_POLYGON_MODE_FILL;
        raster.cullMode=VK_CULL_MODE_BACK_BIT;
        raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth=1;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable=VK_TRUE; depth.depthWriteEnable=VK_TRUE; depth.depthCompareOp=VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState color_attachment{};
        color_attachment.colorWriteMask=0;
        VkPipelineColorBlendStateCreateInfo blending{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blending.attachmentCount=1; blending.pAttachments=&color_attachment;

        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.stageCount=1; info.pStages=stages; info.pVertexInputState=&input; info.pInputAssemblyState=&assembly;
        info.pViewportState=&viewport; info.pRasterizationState=&raster; info.pMultisampleState=&multisample;
        info.pDepthStencilState=&depth; info.pColorBlendState=&blending; info.pDynamicState=&dynamic;
        info.layout=mesh_layout; info.renderPass=render_pass;
        check(vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&info,nullptr,&mesh_depth_pipeline),
              "vkCreateGraphicsPipelines(mesh_depth)");

        // Pass 2: front-face translucent surface + Fresnel silhouette rim (premultiplied alpha).
        info.stageCount=2;
        depth.depthWriteEnable=VK_FALSE;
        depth.depthCompareOp=VK_COMPARE_OP_LESS_OR_EQUAL;
        color_attachment.blendEnable=VK_TRUE;
        color_attachment.srcColorBlendFactor=VK_BLEND_FACTOR_ONE;
        color_attachment.dstColorBlendFactor=VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        color_attachment.colorBlendOp=VK_BLEND_OP_ADD;
        color_attachment.srcAlphaBlendFactor=VK_BLEND_FACTOR_ONE;
        color_attachment.dstAlphaBlendFactor=VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        color_attachment.alphaBlendOp=VK_BLEND_OP_ADD;
        color_attachment.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;
        check(vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&info,nullptr,&mesh_fill_pipeline),
              "vkCreateGraphicsPipelines(mesh_fill)");

        // Pass 3: inverted-hull outer silhouette outline (extruded backfaces, less translucent).
        raster.cullMode=VK_CULL_MODE_FRONT_BIT;
        depth.depthCompareOp=VK_COMPARE_OP_LESS;
        check(vkCreateGraphicsPipelines(device,VK_NULL_HANDLE,1,&info,nullptr,&mesh_outline_pipeline),
              "vkCreateGraphicsPipelines(mesh_outline)");
    }
    void createEyes() {
        uint32_t count=0;
        check(xrEnumerateViewConfigurationViews(instance,system,XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,0,&count,nullptr),"xrEnumerateViewConfigurationViews");
        std::vector<XrViewConfigurationView> configs(count,{XR_TYPE_VIEW_CONFIGURATION_VIEW});
        check(xrEnumerateViewConfigurationViews(instance,system,XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,count,&count,configs.data()),"xrEnumerateViewConfigurationViews");
        if (count!=2) throw std::runtime_error("stereo views required");
        for (int i=0;i<2;++i) {
            auto& eye=eyes[i];
            eye.width=configs[i].recommendedImageRectWidth; eye.height=configs[i].recommendedImageRectHeight;
            XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
            sc.usageFlags=XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT; sc.format=format; sc.sampleCount=1;
            sc.width=eye.width; sc.height=eye.height; sc.faceCount=1; sc.arraySize=1; sc.mipCount=1;
            check(xrCreateSwapchain(session,&sc,&eye.swapchain),"xrCreateSwapchain");
            check(xrEnumerateSwapchainImages(eye.swapchain,0,&count,nullptr),"xrEnumerateSwapchainImages");
            eye.images.resize(count,{XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
            check(xrEnumerateSwapchainImages(eye.swapchain,count,&count,reinterpret_cast<XrSwapchainImageBaseHeader*>(eye.images.data())),"xrEnumerateSwapchainImages");
            VkImageCreateInfo di{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            di.imageType=VK_IMAGE_TYPE_2D; di.format=depth_format; di.extent={eye.width,eye.height,1};
            di.mipLevels=1; di.arrayLayers=1; di.samples=VK_SAMPLE_COUNT_1_BIT; di.tiling=VK_IMAGE_TILING_OPTIMAL;
            di.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            check(vkCreateImage(device,&di,nullptr,&eye.depth),"vkCreateImage(depth)");
            VkMemoryRequirements needs{}; vkGetImageMemoryRequirements(device,eye.depth,&needs);
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=needs.size;
            ai.memoryTypeIndex=memoryType(needs.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            check(vkAllocateMemory(device,&ai,nullptr,&eye.depth_memory),"vkAllocateMemory(depth)");
            check(vkBindImageMemory(device,eye.depth,eye.depth_memory,0),"vkBindImageMemory(depth)");
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.viewType=VK_IMAGE_VIEW_TYPE_2D; vi.image=eye.depth; vi.format=depth_format;
            vi.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
            check(vkCreateImageView(device,&vi,nullptr,&eye.depth_view),"vkCreateImageView(depth)");
            for (const auto& image : eye.images) {
                vi.image=image.image; vi.format=format; vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
                VkImageView color=VK_NULL_HANDLE; check(vkCreateImageView(device,&vi,nullptr,&color),"vkCreateImageView");
                eye.views.push_back(color);
                const VkImageView attachments[]{color,eye.depth_view};
                VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
                fi.renderPass=render_pass; fi.attachmentCount=2; fi.pAttachments=attachments;
                fi.width=eye.width; fi.height=eye.height; fi.layers=1;
                VkFramebuffer framebuffer=VK_NULL_HANDLE; check(vkCreateFramebuffer(device,&fi,nullptr,&framebuffer),"vkCreateFramebuffer");
                eye.framebuffers.push_back(framebuffer);
            }
        }
    }
    void createHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory, void*& mapped) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size=bytes; bi.usage=usage;
        check(vkCreateBuffer(device,&bi,nullptr,&buffer),"vkCreateBuffer");
        VkMemoryRequirements needs{}; vkGetBufferMemoryRequirements(device,buffer,&needs);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=needs.size;
        ai.memoryTypeIndex=memoryType(needs.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkAllocateMemory(device,&ai,nullptr,&memory),"vkAllocateMemory");
        check(vkBindBufferMemory(device,buffer,memory,0),"vkBindBufferMemory");
        check(vkMapMemory(device,memory,0,VK_WHOLE_SIZE,0,&mapped),"vkMapMemory");
    }
    void loadManoMeshes(const std::string& dir) {
        namespace fs = std::filesystem;
        const fs::path p(dir);
        bool loaded_any=false;
        auto try_load=[&](const fs::path& file, int expected_side) {
            if (!fs::is_regular_file(file)) return;
            auto tpl=hand_mesh::loadHandMeshTemplate(file.string());
            const int side=expected_side>=0 ? expected_side : (tpl.is_right ? 1 : 0);
            tpl.is_right=(side==1);
            hand_templates[side]=std::move(tpl);
            custom_templates[side]=true;
            loaded_any=true;
            std::cout << "[Hand OpenXR] loaded " << (side ? "right" : "left") << " MANO mesh: " << file.string()
                      << " (" << hand_templates[side].rest_vertices.size() << " verts, "
                      << (hand_templates[side].indices.size()/3) << " tris)\n";
        };
        if (fs::is_regular_file(p)) {
            try_load(p, -1);
        } else {
            // Prefer generic hand_{left,right}.hmesh (e.g. WebXR generic-hand), fall back to mano_{left,right}.hmesh.
            if (fs::is_regular_file(p/"hand_left.hmesh")) try_load(p/"hand_left.hmesh", 0);
            else try_load(p/"mano_left.hmesh", 0);
            if (fs::is_regular_file(p/"hand_right.hmesh")) try_load(p/"hand_right.hmesh", 1);
            else try_load(p/"mano_right.hmesh", 1);
        }
        if (!loaded_any)
            throw std::runtime_error("no hand_{left,right}.hmesh or mano_{left,right}.hmesh found in " + dir);
    }
    void ensureTemplates() {
        for (int side=0; side<2; ++side) {
            if (!custom_templates[side])
                hand_templates[side]=hand_mesh::buildProceduralHandTemplate(side==1, 2);
        }
    }
    void createFrames() {
        const size_t verts_per_hand=std::max<size_t>({hand_templates[0].rest_vertices.size(),
                                                      hand_templates[1].rest_vertices.size(), 4096});
        const size_t indices_per_hand=std::max<size_t>({hand_templates[0].indices.size(),
                                                        hand_templates[1].indices.size(), 24576});
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex=family; pi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device,&pi,nullptr,&pool),"vkCreateCommandPool");
        for (auto& f : in_flight) {
            VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ca.commandPool=pool; ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount=1;
            check(vkAllocateCommandBuffers(device,&ca,&f.command),"vkAllocateCommandBuffers");
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fi.flags=VK_FENCE_CREATE_SIGNALED_BIT;
            check(vkCreateFence(device,&fi,nullptr,&f.fence),"vkCreateFence");
            void* mapped=nullptr;
            createHostBuffer((kMaxHands*kVerticesPerHand+kHudVertices)*sizeof(Vertex),
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,f.vertices,f.memory,mapped);
            f.mapped=static_cast<Vertex*>(mapped);

            f.mesh_vertex_capacity=kMaxHands*verts_per_hand;
            void* mv=nullptr;
            createHostBuffer(f.mesh_vertex_capacity*sizeof(Vertex),
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,f.mesh_vertices,f.mesh_vertex_memory,mv);
            f.mesh_vertex_mapped=static_cast<Vertex*>(mv);

            f.mesh_index_capacity=kMaxHands*indices_per_hand;
            void* mi=nullptr;
            createHostBuffer(f.mesh_index_capacity*sizeof(uint32_t),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT,f.mesh_indices,f.mesh_index_memory,mi);
            f.mesh_index_mapped=static_cast<uint32_t*>(mi);
        }
    }
    void initialize(const char* appName) {
        if (sphere.size()!=kSphereVertices) throw std::runtime_error("hand sphere template size");
        ensureTemplates();
        createInstance(appName); createDevice(appName); createSession(); createRenderPass(); createPipeline(); createEyes(); createFrames();
        std::cout << "[Hand OpenXR] Session created, eyes " << eyes[0].width << 'x' << eyes[0].height
                  << (convertTime ? ", world-locked at capture time" : ", head-locked")
                  << ", smooth mesh " << (mesh_fill_pipeline ? "ready" : "unavailable")
                  << " (L=" << hand_templates[0].rest_vertices.size() << "v/" << (hand_templates[0].indices.size()/3) << "t"
                  << (hand_templates[0].from_mano ? " MANO" : " procedural")
                  << ", R=" << hand_templates[1].rest_vertices.size() << "v/" << (hand_templates[1].indices.size()/3) << "t"
                  << (hand_templates[1].from_mano ? " MANO" : " procedural") << ")\n";
    }
    bool poll() {
        XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
        XrResult result;
        while ((result=xrPollEvent(instance,&event))==XR_SUCCESS) {
            if (event.type==XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) return false;
            if (event.type==XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) {
                const auto& change=*reinterpret_cast<XrEventDataReferenceSpaceChangePending*>(&event);
                if (change.referenceSpaceType==XR_REFERENCE_SPACE_TYPE_LOCAL) {
                    const std::lock_guard<std::mutex> lock(capturePoseMutex);
                    localChangeTime=change.changeTime;
                    ++spaceChanges;
                }
            }
            if (event.type==XR_TYPE_EVENT_DATA_DISPLAY_REFRESH_RATE_CHANGED_FB) {
                const auto& change=*reinterpret_cast<XrEventDataDisplayRefreshRateChangedFB*>(&event);
                currentRate=change.toDisplayRefreshRate;
                std::cout << "[Hand OpenXR] display refresh " << change.fromDisplayRefreshRate << " -> " << change.toDisplayRefreshRate << " Hz\n";
            }
            if (event.type==XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                state=reinterpret_cast<XrEventDataSessionStateChanged*>(&event)->state;
                std::cout << "[Hand OpenXR] state=" << state << '\n';
                if (state==XR_SESSION_STATE_READY && !running) {
                    XrSessionBeginInfo begin{XR_TYPE_SESSION_BEGIN_INFO}; begin.primaryViewConfigurationType=XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    check(xrBeginSession(session,&begin),"xrBeginSession"); running=true;
                    applyRefreshRate();
                } else if (state==XR_SESSION_STATE_STOPPING && running) {
                    running=false;
                    const std::lock_guard<std::mutex> lock(capturePoseMutex);
                    check(xrEndSession(session),"xrEndSession");
                    ++spaceChanges;
                } else if (state==XR_SESSION_STATE_EXITING || state==XR_SESSION_STATE_LOSS_PENDING) return false;
            }
            event={XR_TYPE_EVENT_DATA_BUFFER};
        }
        if (result!=XR_EVENT_UNAVAILABLE) check(result,"xrPollEvent");
        return true;
    }
    // SteamVR picks a per-app default (steamvr.defaultPerAppRefreshRate, 72 Hz on Frame), which a 30 Hz camera cannot
    // divide evenly: results were then held for 2 or 3 display frames in turn. It applies that rate ~0.1 s after the
    // app connects, after a request made at session begin, so an accepted request is repeated (at most once a second,
    // 10 times) while the predicted display period says the display runs at another rate. SteamVR 2026-11 refuses
    // every rate but the current one (it lists only that); there the per-app preferredRefreshRate setting is the way
    // (run_viewer_full_v3_sync.sh sets it with vrcmd), and a refusal stops the requests.
    float requestTarget=0;
    int rateRequests=0;
    uint64_t lastRateRequest=0;
    void requestRefresh(float hz, const char* why) {
        float before=0; if (getRate) getRate(session,&before);
        const XrResult result=requestRate(session,hz);
        std::cout << "[Hand OpenXR] " << why << ": display " << before << " Hz, requested " << hz << " Hz";
        if (XR_FAILED(result)) {
            requestTarget=0;
            uint32_t count=0;
            std::vector<float> rates;
            if (enumerateRates && XR_SUCCEEDED(enumerateRates(session,0,&count,nullptr)) && count) {
                rates.resize(count);
                if (XR_FAILED(enumerateRates(session,count,&count,rates.data()))) rates.clear();
            }
            std::cout << ": refused (" << result << "), runtime lists";
            for (const float rate : rates) std::cout << ' ' << rate;
            std::cout << "; set the runtime's per-app refresh rate instead";
        }
        std::cout << '\n';
    }
    void applyRefreshRate() {
        if (!requestRate || !(wantedRate>0)) return;
        requestTarget=wantedRate; rateRequests=0; lastRateRequest=monotonicNow();
        requestRefresh(wantedRate,"session begin");
    }
    void keepRefreshRate(uint64_t now, XrDuration period) {
        if (period<=0) return;
        const float hz=float(1e9/double(period));
        currentRate=hz;
        if (!requestRate || !(requestTarget>0) || std::abs(hz-requestTarget)<1.f) return;
        if (rateRequests>=10 || now-lastRateRequest<1000000000ull) return;
        ++rateRequests; lastRateRequest=now;
        requestRefresh(requestTarget,"display period differs");
    }
    uint64_t monotonicFrom(XrTime time) const {
        timespec t{};
        if (!convertTimeBack || XR_FAILED(convertTimeBack(instance,time,&t))) return 0;
        return uint64_t(t.tv_sec)*1000000000ull+uint64_t(t.tv_nsec);
    }
    static uint64_t monotonicNow() {
        timespec t{}; clock_gettime(CLOCK_MONOTONIC,&t);
        return uint64_t(t.tv_sec)*1000000000ull+uint64_t(t.tv_nsec);
    }
    bool locate(XrTime time, XrPosef& pose, bool requireTracked=false) const {
        XrSpaceLocation location{XR_TYPE_SPACE_LOCATION};
        if (XR_FAILED(xrLocateSpace(view,local,time,&location))) return false;
        XrSpaceLocationFlags required=XR_SPACE_LOCATION_POSITION_VALID_BIT|XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        if (requireTracked) required|=XR_SPACE_LOCATION_POSITION_TRACKED_BIT|XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;
        if ((location.locationFlags&required)!=required) return false;
        pose=location.pose; return true;
    }
    bool headPoseAt(uint64_t ns, HeadPose& out, bool requireTracked) const {
        const std::lock_guard<std::mutex> lock(capturePoseMutex);
        if (!convertTime || !running) return false;
        timespec when{}; when.tv_sec=time_t(ns/1000000000ull); when.tv_nsec=long(ns%1000000000ull);
        XrTime time=0; XrPosef pose{};
        if (XR_FAILED(convertTime(instance,&when,&time)) || !locate(time,pose,requireTracked)) return false;
        out.orientation={pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w};
        out.position={pose.position.x,pose.position.y,pose.position.z};
        out.xr_time=time>=localChangeTime ? time : 0;
        out.space_generation=spaceChanges;
        return true;
    }
    int locateHands(XrTime time, std::vector<HandSkeleton>& hands) const {
        if (!handTracking || !running || time<=0) return 0;
        int found=0;
        for (int h=0;h<2;++h) {
            if (!handTrackers[size_t(h)]) continue;
            std::array<XrHandJointLocationEXT,XR_HAND_JOINT_COUNT_EXT> joints{};
            XrHandJointLocationsEXT located{XR_TYPE_HAND_JOINT_LOCATIONS_EXT};
            located.jointCount=XR_HAND_JOINT_COUNT_EXT; located.jointLocations=joints.data();
            XrHandJointsLocateInfoEXT info{XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT}; info.baseSpace=local; info.time=time;
            if (XR_FAILED(locateHandJoints(handTrackers[size_t(h)],&info,&located)) || !located.isActive) continue;
            HandSkeleton hand; hand.right=h==1; hand.joint_count=XR_HAND_JOINT_COUNT_EXT; hand.track=h;
            bool valid=true;
            for (size_t j=0;j<joints.size();++j) {
                valid=valid && (joints[j].locationFlags&XR_SPACE_LOCATION_POSITION_VALID_BIT);
                const auto& p=joints[j].pose.position;
                hand.joints[j]={p.x,p.y,p.z};
                hand.radii[j]=joints[j].radius;
            }
            if (!valid) continue;
            hands.push_back(hand);
            ++found;
        }
        return found;
    }
    struct BuiltScene {
        size_t opaque_vertices = 0;
        size_t mesh_indices = 0;
        float fill_alpha = 0.28f;
        float outline_alpha = 0.85f;
        float outline_width_m = 0.0012f;
    };
    // Builds either lit joint spheres + bone cylinders (Skeleton) or collision-resolved skinned
    // smooth hand meshes (SmoothMesh), plus optional HUD overlay, in LOCAL space.
    BuiltScene build(const HandScene& scene, XrTime display, InFlight& frame_buf) {
        BuiltScene built;
        built.fill_alpha=std::clamp(scene.mesh_fill_alpha,0.0f,1.0f);
        built.outline_alpha=std::clamp(scene.mesh_outline_alpha,0.0f,1.0f);
        built.outline_width_m=std::max(0.0f,scene.mesh_outline_width_m);
        XrPosef head{}; head.orientation.w=1;
        if (!scene.local_space && !locate(display,head)) return built;
        Vertex* out=frame_buf.mapped;
        size_t n=0;
        auto emit=[&](Vec3 p, Vec3 normal, uint32_t color) {
            auto& v=out[n++];
            std::memcpy(v.position,p.data(),12); std::memcpy(v.normal,normal.data(),12); v.rgba=color;
        };
        if (!scene.hud.front().empty()) {
            if (scene.local_space && !locate(display,head)) return built;
            const auto orientation=head.orientation;
            const Vec3 eye{head.position.x,head.position.y,head.position.z};
            const Vec3 normal=rotate(orientation,{0,0,1});
            auto quad=[&](float x, float y, float width, float height, float z, uint32_t color) {
                const Vec3 a=eye+rotate(orientation,{x,y,z}), b=eye+rotate(orientation,{x+width,y,z});
                const Vec3 c=eye+rotate(orientation,{x+width,y-height,z}), d=eye+rotate(orientation,{x,y-height,z});
                emit(a,normal,color); emit(b,normal,color); emit(c,normal,color);
                emit(a,normal,color); emit(c,normal,color); emit(d,normal,color);
            };
            const auto& rgb=scene.hud_color;
            const uint32_t accent=rgba(rgb[0],rgb[1],rgb[2]);
            quad(-.32f,-.14f,.64f,.118f,-1.005f,rgba(17,25,34));
            quad(-.32f,-.14f,.005f,.118f,-1.f,accent);
            for (size_t line=0; line<scene.hud.size(); ++line) {
                const float pixel=line==0?.0028f:.0021f;
                const float top=-.155f-float(line)*.034f;
                const auto& message=scene.hud[line];
                const size_t columns=line==0?35:kHudColumns;
                for (size_t i=0; i<std::min(message.size(),columns); ++i) {
                    const auto glyph=hudGlyph(message[i]);
                    for (size_t col=0; col<glyph.size(); ++col)
                        for (int row=0; row<7; ++row)
                            if (glyph[col]&(1u<<row))
                                quad(-.296f+float(i*6+col)*pixel,top-float(row)*pixel,pixel,pixel,-1.f,
                                     line==0?accent:rgba(233,241,248));
                }
            }
        }
        if (shownSpace!=spaceChanges) { shownHands={}; shownSpace=spaceChanges; }
        for (auto& shown:shownHands) shown.seen=false;

        struct ResolvedHand {
            std::array<Vec3,26> joints{};
            std::array<float,26> radii{};
            int joint_count = 21;
            bool right = false;
        };
        std::vector<ResolvedHand> resolved;
        const size_t count=std::min(scene.hands.size(),size_t(kMaxHands));
        resolved.reserve(count);
        for (size_t h=0;h<count;++h) {
            const auto& hand=scene.hands[h];
            if (hand.joint_count!=21 && hand.joint_count!=26) continue;
            auto joint=hand.joints;
            if (scene.local_space && hand.joint_count==21 && hand.reprojection) {
                if (scene.reprojection_space!=spaceChanges) continue;
                ShownHand* shown=nullptr;
                if (hand.track>=0) {
                    for (auto& s:shownHands) if (s.track==hand.track) shown=&s;
                    for (auto& s:shownHands) if (!shown && s.track<0) { shown=&s; shown->track=hand.track; }
                }
                hand_prediction::DisplaySmoother::Joints predicted;
                if (shown) {
                    shown->seen=true;
                    predicted=shown->smoother.evaluate(hand.reprojection,display,scene.reprojection_max_seconds,
                                                       scene.reprojection_smoothing_seconds);
                } else {
                    predicted=hand.reprojection->predict(double(display-hand.reprojection->captureTime())*1e-9,
                                                         scene.reprojection_max_seconds);
                }
                for (size_t i=0;i<predicted.size();++i) {
                    const auto& p=predicted[i];
                    joint[i]={float(p.x),float(p.y),float(p.z)};
                }
            } else if (!scene.local_space) {
                for (int i=0;i<hand.joint_count;++i)
                    joint[i]=rotate(head.orientation,joint[i])+Vec3{head.position.x,head.position.y,head.position.z};
            }
            bool finite=true;
            for (int i=0;i<hand.joint_count;++i)
                finite=finite && std::isfinite(joint[i][0]+joint[i][1]+joint[i][2]);
            if (!finite) continue;
            resolved.push_back({joint,hand.radii,hand.joint_count,hand.right});
        }
        for (auto& shown:shownHands) if (!shown.seen) shown=ShownHand{};

        const bool use_smooth=scene.render_mode==HandRenderMode::SmoothMesh && mesh_fill_pipeline!=VK_NULL_HANDLE;
        if (use_smooth && !resolved.empty()) {
            std::vector<hand_collision::Joints21> mesh_hands;
            std::vector<bool> mesh_rights;
            mesh_hands.reserve(resolved.size());
            mesh_rights.reserve(resolved.size());
            for (const auto& hand : resolved) {
                if (hand.joint_count==26) {
                    mesh_hands.push_back(hand_mesh::map26To21(hand.joints));
                } else {
                    hand_collision::Joints21 j21{};
                    for (int i=0;i<21;++i) j21[i]=hand.joints[i];
                    mesh_hands.push_back(j21);
                }
                mesh_rights.push_back(hand.right);
            }
            if (scene.finger_collision) {
                hand_collision::resolveHandCollisions(mesh_hands,mesh_rights);
            }
            size_t out_v=0, out_i=0;
            for (size_t h=0;h<mesh_hands.size();++h) {
                const auto& tpl=hand_templates[mesh_rights[h] ? 1 : 0];
                const size_t nv=tpl.rest_vertices.size(), ni=tpl.indices.size();
                if (out_v+nv>frame_buf.mesh_vertex_capacity || out_i+ni>frame_buf.mesh_index_capacity) break;
                hand_mesh::skinHandMesh(tpl,mesh_hands[h],scratch_mesh);
                const uint32_t base_color=mesh_rights[h] ? rgba(95,205,255) : rgba(255,175,85);
                for (size_t v=0;v<nv;++v) {
                    auto& dst=frame_buf.mesh_vertex_mapped[out_v+v];
                    std::memcpy(dst.position,scratch_mesh.positions[v].data(),12);
                    std::memcpy(dst.normal,scratch_mesh.normals[v].data(),12);
                    dst.rgba=base_color;
                }
                for (size_t k=0;k<ni;++k) {
                    frame_buf.mesh_index_mapped[out_i+k]=uint32_t(out_v)+tpl.indices[k];
                }
                out_v+=nv;
                out_i+=ni;
            }
            built.opaque_vertices=n;
            built.mesh_indices=out_i;
            return built;
        }

        for (const auto& hand : resolved) {
            const auto& joint=hand.joints;
            const uint32_t joint_color=hand.right?rgba(110,215,255):rgba(255,180,90);
            const uint32_t tip_color=hand.right?rgba(200,245,255):rgba(255,230,170);
            const uint32_t bone_color=hand.right?rgba(40,140,215):rgba(215,115,40);
            for (int i=0;i<hand.joint_count;++i) {
                const bool tip=hand.joint_count==26 ? (i==5||i==10||i==15||i==20||i==25)
                                                    : (i==4||i==8||i==12||i==16||i==20);
                const float radius=hand.radii[i]>0 ? hand.radii[i] : (i==0?.0095f:tip?.0065f:.0075f);
                for (const auto& unit : sphere) emit(joint[i]+unit*radius,unit,tip?tip_color:joint_color);
            }
            auto draw_bone=[&](const int (&bone)[2]) {
                const Vec3 a=joint[bone[0]], b=joint[bone[1]], axis=b-a;
                const float len=length(axis);
                if (len<1e-5f) return;
                const Vec3 d=axis*(1/len);
                const Vec3 helper=std::abs(d[0])<.9f?Vec3{1,0,0}:Vec3{0,1,0};
                Vec3 x=cross(d,helper); x=x*(1/length(x)); const Vec3 y=cross(d,x);
                constexpr float r=.0035f;
                for (int s=0;s<kCylinderSides;++s) {
                    const float t0=2*kPi*s/kCylinderSides, t1=2*kPi*(s+1)/kCylinderSides;
                    const Vec3 n0=x*std::cos(t0)+y*std::sin(t0), n1=x*std::cos(t1)+y*std::sin(t1);
                    emit(a+n0*r,n0,bone_color); emit(b+n0*r,n0,bone_color); emit(b+n1*r,n1,bone_color);
                    emit(a+n0*r,n0,bone_color); emit(b+n1*r,n1,bone_color); emit(a+n1*r,n1,bone_color);
                }
            };
            if (hand.joint_count==26) {
                for (const auto& bone : kMercuryBones) draw_bone(bone);
            } else {
                for (const auto& bone : kBones) draw_bone(bone);
            }
        }
        built.opaque_vertices=n;
        return built;
    }
    XrFrameTiming render(const SceneSource& source) {
        XrFrameTiming timing;
        if (!running) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); return timing; }
        XrFrameWaitInfo wait{XR_TYPE_FRAME_WAIT_INFO}; XrFrameState frame{XR_TYPE_FRAME_STATE};
        check(xrWaitFrame(session,&wait,&frame),"xrWaitFrame");
        timing.wait_ns=monotonicNow();
        timing.display_ns=monotonicFrom(frame.predictedDisplayTime);
        timing.period_ns=frame.predictedDisplayPeriod>0 ? uint64_t(frame.predictedDisplayPeriod) : 0;
        timing.display_xr_time=frame.predictedDisplayTime;
        keepRefreshRate(timing.wait_ns,frame.predictedDisplayPeriod);
        XrFrameBeginInfo begin{XR_TYPE_FRAME_BEGIN_INFO}; check(xrBeginFrame(session,&begin),"xrBeginFrame");
        if (latchDelayNs) {
            const uint64_t until=timing.wait_ns+latchDelayNs, now=monotonicNow();
            if (until>now) std::this_thread::sleep_for(std::chrono::nanoseconds(until-now));
        }
        std::array<XrView,2> views{{{XR_TYPE_VIEW},{XR_TYPE_VIEW}}};
        std::array<XrCompositionLayerProjectionView,2> projection_views{{{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}}};
        XrCompositionLayerProjection projection{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        bool submitted=false;
        if (frame.shouldRender || renderHidden) {
            XrViewLocateInfo locate_info{XR_TYPE_VIEW_LOCATE_INFO}; locate_info.viewConfigurationType=XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
            locate_info.displayTime=frame.predictedDisplayTime; locate_info.space=local;
            XrViewState located{XR_TYPE_VIEW_STATE}; uint32_t count=0;
            check(xrLocateViews(session,&locate_info,&located,2,&count,views.data()),"xrLocateViews");
            const XrViewStateFlags valid=XR_VIEW_STATE_POSITION_VALID_BIT|XR_VIEW_STATE_ORIENTATION_VALID_BIT;
            if (count==2 && (located.viewStateFlags&valid)==valid) {
                auto& f=in_flight[frames%2];
                check(vkWaitForFences(device,1,&f.fence,VK_TRUE,2000000000ull),"vkWaitForFences");
                std::array<uint32_t,2> index{};
                for (int i=0;i<2;++i) {
                    XrSwapchainImageAcquireInfo acquire{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
                    check(xrAcquireSwapchainImage(eyes[i].swapchain,&acquire,&index[i]),"xrAcquireSwapchainImage");
                    XrSwapchainImageWaitInfo ready{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO}; ready.timeout=XR_INFINITE_DURATION;
                    check(xrWaitSwapchainImage(eyes[i].swapchain,&ready),"xrWaitSwapchainImage");
                }
                // Latch the scene only now: everything that can block has already returned.
                timing.latch_ns=monotonicNow();
                const BuiltScene built=build(source(timing),frame.predictedDisplayTime,f);
                check(vkResetFences(device,1,&f.fence),"vkResetFences");
                check(vkResetCommandBuffer(f.command,0),"vkResetCommandBuffer");
                VkCommandBufferBeginInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; cb.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                check(vkBeginCommandBuffer(f.command,&cb),"vkBeginCommandBuffer");
                for (int i=0;i<2;++i) {
                    const auto& eye=eyes[i];
                    VkClearValue clear[2]{}; clear[0].color={{0,0,0,0}}; clear[1].depthStencil={1,0};
                    VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                    rp.renderPass=render_pass; rp.framebuffer=eye.framebuffers.at(index[i]);
                    rp.renderArea.extent={eye.width,eye.height}; rp.clearValueCount=2; rp.pClearValues=clear;
                    vkCmdBeginRenderPass(f.command,&rp,VK_SUBPASS_CONTENTS_INLINE);
                    if (built.opaque_vertices || built.mesh_indices) {
                        const VkViewport viewport{0,0,float(eye.width),float(eye.height),0,1};
                        const VkRect2D scissor{{0,0},{eye.width,eye.height}};
                        vkCmdSetViewport(f.command,0,1,&viewport); vkCmdSetScissor(f.command,0,1,&scissor);
                        const Mat4 matrix=FrameSpatialCloud::multiply(FrameSpatialCloud::projectionFromFov(views[i].fov,.03f,20.f),
                                                                      FrameSpatialCloud::viewFromPose(views[i].pose));
                        const VkDeviceSize offset=0;
                        if (built.opaque_vertices) {
                            vkCmdBindPipeline(f.command,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
                            vkCmdBindVertexBuffers(f.command,0,1,&f.vertices,&offset);
                            Push push{};
                            std::memcpy(push.view_projection,matrix.m,sizeof(matrix.m));
                            push.eye[0]=views[i].pose.position.x; push.eye[1]=views[i].pose.position.y; push.eye[2]=views[i].pose.position.z;
                            vkCmdPushConstants(f.command,layout,VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(push),&push);
                            vkCmdDraw(f.command,uint32_t(built.opaque_vertices),1,0,0);
                        }
                        if (built.mesh_indices) {
                            vkCmdBindVertexBuffers(f.command,0,1,&f.mesh_vertices,&offset);
                            vkCmdBindIndexBuffer(f.command,f.mesh_indices,0,VK_INDEX_TYPE_UINT32);
                            MeshPush mp{};
                            std::memcpy(mp.view_projection,matrix.m,sizeof(matrix.m));
                            mp.eye[0]=views[i].pose.position.x; mp.eye[1]=views[i].pose.position.y;
                            mp.eye[2]=views[i].pose.position.z; mp.eye[3]=0.0f;
                            mp.style[0]=built.fill_alpha; mp.style[1]=built.outline_alpha;
                            mp.style[2]=1.35f; mp.style[3]=0.0f;
                            const VkShaderStageFlags stages=VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
                            // Pass 1: front-face depth prepass.
                            vkCmdBindPipeline(f.command,VK_PIPELINE_BIND_POINT_GRAPHICS,mesh_depth_pipeline);
                            vkCmdPushConstants(f.command,mesh_layout,stages,0,sizeof(mp),&mp);
                            vkCmdDrawIndexed(f.command,uint32_t(built.mesh_indices),1,0,0,0);
                            // Pass 2: translucent lit surface + less-translucent Fresnel silhouette rim.
                            vkCmdBindPipeline(f.command,VK_PIPELINE_BIND_POINT_GRAPHICS,mesh_fill_pipeline);
                            vkCmdDrawIndexed(f.command,uint32_t(built.mesh_indices),1,0,0,0);
                            // Pass 3: inverted-hull outer silhouette outline.
                            if (built.outline_width_m>0.0f) {
                                mp.eye[3]=built.outline_width_m;
                                mp.style[3]=1.0f;
                                vkCmdBindPipeline(f.command,VK_PIPELINE_BIND_POINT_GRAPHICS,mesh_outline_pipeline);
                                vkCmdPushConstants(f.command,mesh_layout,stages,0,sizeof(mp),&mp);
                                vkCmdDrawIndexed(f.command,uint32_t(built.mesh_indices),1,0,0,0);
                            }
                        }
                    }
                    vkCmdEndRenderPass(f.command);
                }
                check(vkEndCommandBuffer(f.command),"vkEndCommandBuffer");
                VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount=1; submit.pCommandBuffers=&f.command;
                check(vkQueueSubmit(queue,1,&submit,f.fence),"vkQueueSubmit");
                for (int i=0;i<2;++i) {
                    XrSwapchainImageReleaseInfo release{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
                    check(xrReleaseSwapchainImage(eyes[i].swapchain,&release),"xrReleaseSwapchainImage");
                    projection_views[i].pose=views[i].pose; projection_views[i].fov=views[i].fov;
                    projection_views[i].subImage.swapchain=eyes[i].swapchain;
                    projection_views[i].subImage.imageRect.extent={int32_t(eyes[i].width),int32_t(eyes[i].height)};
                }
                // SteamVR's Frame passthrough is revealed through a transparent projection layer.
                projection.layerFlags=XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
                projection.space=local; projection.viewCount=2; projection.views=projection_views.data();
                submitted=true;
            }
        }
        const XrCompositionLayerBaseHeader* layer=reinterpret_cast<const XrCompositionLayerBaseHeader*>(&projection);
        XrFrameEndInfo end{XR_TYPE_FRAME_END_INFO}; end.displayTime=frame.predictedDisplayTime; end.environmentBlendMode=blend;
        end.layerCount=submitted?1:0; end.layers=submitted?&layer:nullptr;
        check(xrEndFrame(session,&end),"xrEndFrame");
        timing.submit_ns=monotonicNow();
        if (++frames%600==0) std::cout << "[Hand OpenXR] submitted=" << frames << " visible=" << frame.shouldRender << '\n';
        return timing;
    }
};
HandViewerXr::HandViewerXr() : impl_(std::make_unique<Impl>()) {}
HandViewerXr::~HandViewerXr()=default;
void HandViewerXr::loadManoMeshes(const std::string& dir) { impl_->loadManoMeshes(dir); }
void HandViewerXr::enableRightButton() { impl_->wantButton=true; }
bool HandViewerXr::rightButtonPressed() { return impl_->buttonPressed(); }
void HandViewerXr::initialize(const char* appName) { impl_->initialize(appName); }
bool HandViewerXr::pollEvents() { return impl_->poll(); }
bool HandViewerXr::active() const { return impl_->running && (impl_->state==XR_SESSION_STATE_VISIBLE || impl_->state==XR_SESSION_STATE_FOCUSED); }
bool HandViewerXr::smoothMeshAvailable() const { return impl_->mesh_fill_pipeline != VK_NULL_HANDLE; }
bool HandViewerXr::capturePoseSupported() const { return impl_->convertTime != nullptr; }
uint64_t HandViewerXr::referenceSpaceChanges() const { return impl_->spaceChanges; }
bool HandViewerXr::headPoseAt(uint64_t ns, HeadPose& pose, bool requireTracked) const {
    return impl_->headPoseAt(ns,pose,requireTracked);
}
void HandViewerXr::requestRefreshRate(float hz) { impl_->wantedRate=hz>0 ? hz : 0; }
void HandViewerXr::renderWhenHidden(bool on) { impl_->renderHidden=on; }
void HandViewerXr::setLatchDelay(double ms) { impl_->latchDelayNs=ms>0 ? uint64_t(ms*1e6) : 0; }
void HandViewerXr::enableHandTracking(bool on) { impl_->wantHands=on; }
bool HandViewerXr::handTrackingSupported() const { return impl_->handTracking; }
int HandViewerXr::locateHands(int64_t xrTime, std::vector<HandSkeleton>& hands) const { return impl_->locateHands(XrTime(xrTime),hands); }
float HandViewerXr::refreshRate() const { return impl_->currentRate; }
XrFrameTiming HandViewerXr::render(const SceneSource& source) { return impl_->render(source); }
void HandViewerXr::render(const HandScene& scene) {
    impl_->render([&](const XrFrameTiming&) -> const HandScene& { return scene; });
}
