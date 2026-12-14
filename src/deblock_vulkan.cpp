#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <VSVulkan4.h>

#include "deblock.h"

using namespace std::string_literals;

namespace {

constexpr int groupSize = 128;
constexpr int halo = 3; // invocations at each end of a workgroup that only compute context for the others
constexpr int segment = 8; // block rows per workgroup
constexpr int errorSize = 1024;

// The edge order of the CPU path bounds what a sample depends on: a block row's horizontal edges filter rows 2 and 3 of the block row above after their
// vertical edges and only read row 1, whose horizontal edge q1 doesn't depend on its p2 (row 1 of the block row above that). So a workgroup starts its segment
// two block rows early. Likewise the p2 of a vertical edge is the q1 the edge to its left filtered, computed from the five columns before it.
constexpr std::string_view kernel = R"glsl(
layout(local_size_x = GROUP_SIZE) in;

layout(set = 0, binding = 0, std430) readonly buffer Src { SAMPLE_T src[]; };
layout(set = 0, binding = 1, std430) writeonly buffer Dst { SAMPLE_T dst[]; };

layout(push_constant, std430) uniform Push {
    int width;
    int height;
    uint stride;
    int edgeWidth;  // the plane's filtered area, a multiple of 4 that may extend up to 3 samples past the plane
    int edgeHeight;
    THRESHOLD_T alpha;
    THRESHOLD_T beta;
    THRESHOLD_T c0;
    THRESHOLD_T c1;
    int peak;
} pc;

// Rows 0 and 1, then rows 2 and 3 of a block row, double buffered. Column i of invocation t is at [i][t], free of bank conflicts.
shared V2 lines[2][2][4][GROUP_SIZE];

V2 alpha;
V2 beta;
V2 c0;
V2 c1;

bvec2 both(bvec2 a, bvec2 b) {
    return bvec2(a.x && b.x, a.y && b.y);
}

// Filters two lines across the edge between p0 and q0. The new q1 doesn't depend on p2.
void deblockCore(V2 p2, inout V2 p1, inout V2 p0, inout V2 q0, inout V2 q1, V2 q2) {
    const bvec2 mask = both(both(lessThan(abs(p0 - q0), alpha), lessThan(abs(p1 - p0), beta)), lessThan(abs(q0 - q1), beta));
    const bvec2 apMask = lessThan(abs(p2 - p0), beta);
    const bvec2 aqMask = lessThan(abs(q2 - q0), beta);
    const V2 c = c0 + mix(V2(0), c1, apMask) + mix(V2(0), c1, aqMask);
#ifdef FLOAT_SAMPLES
    const V2 avg = (p0 + q0) * S1(0.5);
    const V2 delta = clamp(((q0 - p0) * S1(4) + p1 - q1) * S1(0.125), -c, c);
    const V2 deltap1 = clamp((p2 + avg - p1 * S1(2)) * S1(0.5), -c0, c0);
    const V2 deltaq1 = clamp((q2 + avg - q1 * S1(2)) * S1(0.5), -c0, c0);
    p0 = mix(p0, p0 + delta, mask);
    q0 = mix(q0, q0 - delta, mask);
#else
    const V2 avg = (p0 + q0 + 1) >> 1;
    const V2 delta = clamp((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -c, c);
    const V2 deltap1 = clamp((p2 + avg - (p1 << 1)) >> 1, -c0, c0);
    const V2 deltaq1 = clamp((q2 + avg - (q1 << 1)) >> 1, -c0, c0);
    p0 = mix(p0, clamp(p0 + delta, 0, pc.peak), mask);
    q0 = mix(q0, clamp(q0 - delta, 0, pc.peak), mask);
#endif
    p1 = mix(p1, p1 + deltap1, both(mask, apMask));
    q1 = mix(q1, q1 + deltaq1, both(mask, aqMask));
}

// The sample the CPU path's padding with resize.Point puts at index i, mirrored past the end.
int mirror(int i, int size) {
    return max(i < size ? i : 2 * size - 1 - i, 0);
}

void put(int y, int x, bool inside, S1 value) {
    if (inside && y < pc.height)
        dst[y * pc.stride + x] = SAMPLE_T(value);
}

void main() {
    alpha = V2(pc.alpha);
    beta = V2(pc.beta);
    c0 = V2(pc.c0);
    c1 = V2(pc.c1);

    const int t = int(gl_LocalInvocationID.x);
    // The invocation owns columns x - 2 to x + 1 around the vertical edge at x.
    const int x = 4 * (int(gl_WorkGroupID.x) * (GROUP_SIZE - 2 * HALO) + t - HALO);
    const bool writer = t >= HALO && t < GROUP_SIZE - HALO;
    const bool verEdge = x >= 4 && x < pc.edgeWidth && t > 0 && t < GROUP_SIZE - 1;
    const bool horLeft = x <= pc.edgeWidth;
    const bool horRight = x < pc.edgeWidth;

    int srcColumn[4];
    bool inside[4];
    for (int i = 0; i < 4; i++) {
        srcColumn[i] = mirror(x - 2 + i, pc.width);
        inside[i] = writer && x - 2 + i >= 0 && x - 2 + i < pc.width;
    }

    const int blockRows = (pc.height + 3) / 4;
    const int edgeRows = pc.edgeHeight / 4;
    const int first = int(gl_WorkGroupID.y) * SEGMENT;
    const int end = min(first + SEGMENT, blockRows);

    // Column pairs of the finished row 4b - 3, and of rows 4b - 2 and 4b - 1 after their vertical edges: the p2, p1 and p0 of the horizontal edge at 4b.
    V2 above[2] = V2[2](V2(0), V2(0));
    V2 p1Row[2] = above;
    V2 p0Row[2] = above;

    for (int b = max(first - 2, 0); b < end; b++) {
        const int y = 4 * b;
        V2 rows[4][2];
        for (int r = 0; r < 4; r++) {
            const uint row = mirror(y + r, pc.height) * pc.stride;
            for (int k = 0; k < 2; k++)
                rows[r][k] = V2(S1(src[row + srcColumn[2 * k]]), S1(src[row + srcColumn[2 * k + 1]]));
        }

        V2 p1[2] = p1Row;
        V2 p0[2] = p0Row;
        V2 q0[2] = rows[0];
        V2 q1[2] = rows[1];
        if (b > 0 && b < edgeRows) {
            if (horLeft)
                deblockCore(above[0], p1[0], p0[0], q0[0], q1[0], rows[2][0]);
            if (horRight)
                deblockCore(above[1], p1[1], p0[1], q0[1], q1[1], rows[2][1]);
        }

        const bool owned = b >= first;
        if (owned && b > 0) {
            for (int i = 0; i < 4; i++) {
                put(y - 2, x - 2 + i, inside[i], p1[i / 2][i % 2]);
                put(y - 1, x - 2 + i, inside[i], p0[i / 2][i % 2]);
            }
        }

        const int slot = b & 1;
        for (int i = 0; i < 4; i++) {
            lines[slot][0][i][t] = V2(q0[i / 2][i % 2], q1[i / 2][i % 2]);
            lines[slot][1][i][t] = V2(rows[2][i / 2][i % 2], rows[3][i / 2][i % 2]);
        }
        barrier();

        V2 columns[2][4];
        for (int m = 0; m < 2; m++) {
            for (int i = 0; i < 4; i++)
                columns[m][i] = lines[slot][m][i][t];
        }
        if (verEdge && b < edgeRows) {
            for (int m = 0; m < 2; m++) {
                V2 p2 = lines[slot][m][3][t - 1];
                if (x >= 8) {
                    V2 leftP1 = lines[slot][m][0][t - 1];
                    V2 leftP0 = lines[slot][m][1][t - 1];
                    V2 leftQ0 = lines[slot][m][2][t - 1];
                    deblockCore(V2(0), leftP1, leftP0, leftQ0, p2, columns[m][0]);
                }
                deblockCore(p2, columns[m][0], columns[m][1], columns[m][2], columns[m][3], lines[slot][m][0][t + 1]);
            }
        }

        if (owned) {
            for (int i = 0; i < 4; i++) {
                put(y, x - 2 + i, inside[i], columns[0][i].x);
                put(y + 1, x - 2 + i, inside[i], columns[0][i].y);
                if (b == blockRows - 1) {
                    put(y + 2, x - 2 + i, inside[i], columns[1][i].x);
                    put(y + 3, x - 2 + i, inside[i], columns[1][i].y);
                }
            }
        }

        above = V2[2](V2(columns[0][0].y, columns[0][1].y), V2(columns[0][2].y, columns[0][3].y));
        p1Row = V2[2](V2(columns[1][0].x, columns[1][1].x), V2(columns[1][2].x, columns[1][3].x));
        p0Row = V2[2](V2(columns[1][0].y, columns[1][1].y), V2(columns[1][2].y, columns[1][3].y));
    }
}
)glsl";

struct Push {
    std::int32_t width;
    std::int32_t height;
    std::uint32_t stride;
    std::int32_t edgeWidth;
    std::int32_t edgeHeight;
    std::int32_t alpha;
    std::int32_t beta;
    std::int32_t c0;
    std::int32_t c1;
    std::int32_t peak;
};

struct ShaderFree {
    const VSVULKANAPI* vkapi{};

    void operator()(VSGPUShader* shader) const noexcept { vkapi->freeGPUShader(shader); }
};

struct VulkanData {
    NodePtr node;
    std::vector<DeblockData::Plane> planes;
    Push thresholds{};
    const VSVULKANAPI* vkapi{};
    const VSVulkanFunctions* vk{};
    VkDevice device{};
    VkDescriptorSetLayout setLayout{};
    VkPipelineLayout pipelineLayout{};
    VkPipeline pipeline{};
    VkDeviceSize maxStorageBufferRange{};
    VSGPUExecPool* pool{};

    VulkanData() = default;
    VulkanData(const VulkanData&) = delete;
    VulkanData(VulkanData&&) = delete;
    VulkanData& operator=(const VulkanData&) = delete;
    VulkanData& operator=(VulkanData&&) = delete;

    ~VulkanData() {
        // Unless the pool drains, a dispatch may still use the pipeline, and freeing the pool could let the device go before it: leak both instead.
        std::array<char, errorSize> error{};
        if (pool && !vsGPUDrainSafeToDestroy(vkapi->gpuExecPoolWaitIdle(pool, error.data(), errorSize)))
            return;
        if (vk) {
            vk->vkDestroyPipeline(device, pipeline, nullptr);
            vk->vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            vk->vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
        }
        if (pool)
            vkapi->freeGPUExecPool(pool);
    }
};

std::string kernelSource(const VSVideoFormat& format, bool halfMath) {
    std::string source = "#version 460\n#extension GL_EXT_shader_8bit_storage : require\n#extension GL_EXT_shader_16bit_storage : require\n";
    if (halfMath)
        source += "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";

    source += "#define GROUP_SIZE " + std::to_string(groupSize) + "\n";
    source += "#define HALO " + std::to_string(halo) + "\n";
    source += "#define SEGMENT " + std::to_string(segment) + "\n";

    if (format.sampleType == stInteger) {
        source += format.bytesPerSample == 1 ? "#define SAMPLE_T uint8_t\n" : "#define SAMPLE_T uint16_t\n";
        source += "#define S1 int\n#define V2 ivec2\n#define THRESHOLD_T int\n";
    } else {
        source += format.bytesPerSample == 2 ? "#define SAMPLE_T float16_t\n" : "#define SAMPLE_T float\n";
        source += halfMath ? "#define S1 float16_t\n#define V2 f16vec2\n" : "#define S1 float\n#define V2 vec2\n";
        source += "#define FLOAT_SAMPLES\n#define THRESHOLD_T float\n";
    }

    source += kernel;
    return source;
}

bool supportsHalfMath(const VSVulkanFunctions& vk, VkPhysicalDevice physicalDevice) noexcept {
    VkPhysicalDeviceVulkan12Features features12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 features{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &features12};
    vk.vkGetPhysicalDeviceFeatures2(physicalDevice, &features);
    return features12.shaderFloat16 == VK_TRUE;
}

constexpr std::uint32_t horizontalGroups(int planeWidth, int edgeWidth) noexcept {
    // An invocation per 4 columns centred on x = 0, 4, ..., covering the plane and the column right of the filtered area that its last vertical edge reads.
    const int units = std::max((planeWidth + 5) / 4, edgeWidth / 4 + 1);
    constexpr int groupUnits = groupSize - 2 * halo;
    return static_cast<std::uint32_t>((units + groupUnits - 1) / groupUnits);
}

constexpr std::uint32_t verticalGroups(int planeHeight) noexcept {
    return static_cast<std::uint32_t>((std::int64_t{planeHeight} + 4 * segment - 1) / (4 * segment));
}

void recordPlane(const VulkanData& d, VkCommandBuffer cmd, const VSFrame* src, const VSFrame* dst, DeblockData::Plane plane, const VSAPI* vsapi) {
    VSVulkanPlaneInfo srcPlane{};
    VSVulkanPlaneInfo dstPlane{};
    d.vkapi->getGPUPlane(src, plane.index, &srcPlane);
    d.vkapi->getGPUPlane(dst, plane.index, &dstPlane);

    const std::array buffers{VkDescriptorBufferInfo{.buffer = srcPlane.buffer, .range = VK_WHOLE_SIZE},
                             VkDescriptorBufferInfo{.buffer = dstPlane.buffer, .range = VK_WHOLE_SIZE}};
    const auto write = [&buffers](std::uint32_t binding) {
        return VkWriteDescriptorSet{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                    .dstBinding = binding,
                                    .descriptorCount = 1,
                                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    .pBufferInfo = &buffers.at(binding)};
    };
    const std::array writes{write(0), write(1)};
    d.vk->vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipelineLayout, 0, static_cast<std::uint32_t>(writes.size()), writes.data());

    Push push = d.thresholds;
    push.width = vsapi->getFrameWidth(src, plane.index);
    push.height = vsapi->getFrameHeight(src, plane.index);
    push.stride = static_cast<std::uint32_t>(vsapi->getStride(src, plane.index) / vsapi->getVideoFrameFormat(src)->bytesPerSample);
    push.edgeWidth = (plane.width + 3) & ~3;
    push.edgeHeight = (plane.height + 3) & ~3;
    const VkPushConstantsInfo pushInfo{.sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                                       .layout = d.pipelineLayout,
                                       .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                       .size = sizeof(push),
                                       .pValues = &push};
    d.vk->vkCmdPushConstants2(cmd, &pushInfo);

    d.vk->vkCmdDispatch(cmd, horizontalGroups(push.width, push.edgeWidth), verticalGroups(push.height), 1);
}

const VSFrame* VS_CC vulkanGetFrame(int n, int activationReason, void* instanceData, void**, VSFrameContext* frameCtx, VSCore* core,
                                    const VSAPI* vsapi) noexcept {
    const auto* d = static_cast<const VulkanData*>(instanceData);

    switch (activationReason) {
    case arInitial:
        vsapi->requestFrameFilter(n, d->node.get(), frameCtx);
        break;
    case arAllFramesReady: {
        const FramePtr src{vsapi->getFrameFilter(n, d->node.get(), frameCtx), VSFree{vsapi}};
        if (d->planes.empty())
            return vsapi->addFrameRef(src.get());
        // Planes are bound whole.
        for (const auto& plane : d->planes) {
            const auto bytes = static_cast<VkDeviceSize>(vsapi->getStride(src.get(), plane.index)) * vsapi->getFrameHeight(src.get(), plane.index);
            if (bytes > d->maxStorageBufferRange) {
                vsapi->setFilterError("Deblock: a plane exceeds the device's maxStorageBufferRange", frameCtx);
                return nullptr;
            }
        }

        const VSVideoFormat* format = vsapi->getVideoFrameFormat(src.get());
        const int width = vsapi->getFrameWidth(src.get(), 0);
        const int height = vsapi->getFrameHeight(src.get(), 0);

        // Unfiltered planes are shared. newVideoFrame2 takes the residency from them, so a frame of only new planes needs newGPUVideoFrame.
        std::array planeSrc{src.get(), src.get(), src.get()};
        for (const auto& plane : d->planes)
            planeSrc.at(plane.index) = nullptr;
        constexpr std::array planeIndices{0, 1, 2};
        std::unique_ptr<VSFrame, VSFree> dst{std::ssize(d->planes) == format->numPlanes
                                                 ? d->vkapi->newGPUVideoFrame(format, width, height, src.get(), core)
                                                 : vsapi->newVideoFrame2(format, width, height, planeSrc.data(), planeIndices.data(), src.get(), core),
                                             VSFree{vsapi}};

        std::array<char, errorSize> error{};
        VSGPUExecContext* ctx = d->vkapi->gpuExecAcquire(d->pool, error.data(), errorSize);
        if (!ctx) {
            vsapi->setFilterError(("Deblock: "s + error.data()).c_str(), frameCtx);
            return nullptr;
        }

        d->vkapi->gpuExecReadsFrame(ctx, src.get());
        VkCommandBuffer cmd = d->vkapi->gpuExecCommandBuffer(ctx);
        d->vk->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipeline);
        for (const auto& plane : d->planes) {
            d->vkapi->gpuExecWritesPlane(ctx, dst.get(), plane.index);
            recordPlane(*d, cmd, src.get(), dst.get(), plane, vsapi);
        }

        if (d->vkapi->gpuExecSubmit(ctx, nullptr, error.data(), errorSize)) {
            vsapi->setFilterError(("Deblock: "s + error.data()).c_str(), frameCtx);
            return nullptr;
        }

        return dst.release();
    }
    default:
        break;
    }

    return nullptr;
}

void VS_CC vulkanFree(void* instanceData, VSCore*, const VSAPI*) noexcept {
    delete static_cast<VulkanData*>(instanceData);
}

} // namespace

void createVulkanFilter(NodePtr node, std::vector<DeblockData::Plane>&& planes, const Params& params, VSMap* out, VSCore* core, const VSAPI* vsapi) {
    const VSVideoInfo* vi = vsapi->getVideoInfo(node.get());
    const bool isFloat = vi->format.sampleType == stFloat;
    const auto threshold = [isFloat](int value) { return isFloat ? std::bit_cast<std::int32_t>(normalize(value)) : value; };

    auto d = std::make_unique<VulkanData>();
    d->node = std::move(node);
    d->planes = std::move(planes);
    d->thresholds = {
        .alpha = threshold(params.alpha),
        .beta = threshold(params.beta),
        .c0 = threshold(params.c0),
        .c1 = threshold(params.c1),
        .peak = params.peak,
    };
    d->vkapi = vsapi->getVulkanAPI();

    std::array<char, errorSize> error{};
    VSVulkanCoreHandles handles{};
    if (d->vkapi->getVulkanHandles(core, &handles, error.data(), errorSize))
        throw std::runtime_error{error.data()};
    d->device = handles.device;
    d->vk = d->vkapi->getVulkanFunctions(core, error.data(), errorSize);
    if (!d->vk)
        throw std::runtime_error{error.data()};
    const VSVulkanFunctions& vk = *d->vk;

    VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    vk.vkGetPhysicalDeviceProperties2(handles.physicalDevice, &properties);
    const VkPhysicalDeviceLimits& limits = properties.properties.limits;
    d->maxStorageBufferRange = limits.maxStorageBufferRange;
    for (const auto& plane : d->planes) {
        if (horizontalGroups(vi->width >> (plane.index ? vi->format.subSamplingW : 0), (plane.width + 3) & ~3) > limits.maxComputeWorkGroupCount[0])
            throw std::runtime_error{"the clip is too wide for the device's maxComputeWorkGroupCount"};
        if (verticalGroups(vi->height >> (plane.index ? vi->format.subSamplingH : 0)) > limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error{"the clip is too tall for the device's maxComputeWorkGroupCount"};
    }

    constexpr auto binding = [](std::uint32_t index) {
        return VkDescriptorSetLayoutBinding{
            .binding = index, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    };
    const std::array bindings{binding(0), binding(1)};
    const VkDescriptorSetLayoutCreateInfo setInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                  .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                                  .bindingCount = static_cast<std::uint32_t>(bindings.size()),
                                                  .pBindings = bindings.data()};
    VkDescriptorSetLayout setLayout{};
    if (vk.vkCreateDescriptorSetLayout(d->device, &setInfo, nullptr, &setLayout) != VK_SUCCESS)
        throw std::runtime_error{"failed to create the descriptor set layout"};
    d->setLayout = setLayout;

    const VkPushConstantRange pushRange{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(Push)};
    const VkPipelineLayoutCreateInfo layoutInfo{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                                .setLayoutCount = 1,
                                                .pSetLayouts = &d->setLayout,
                                                .pushConstantRangeCount = 1,
                                                .pPushConstantRanges = &pushRange};
    VkPipelineLayout pipelineLayout{};
    if (vk.vkCreatePipelineLayout(d->device, &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS)
        throw std::runtime_error{"failed to create the pipeline layout"};
    d->pipelineLayout = pipelineLayout;

    const bool halfMath = isFloat && vi->format.bytesPerSample == 2 && supportsHalfMath(vk, handles.physicalDevice);
    const std::string source = kernelSource(vi->format, halfMath);
    const std::unique_ptr<VSGPUShader, ShaderFree> shader{d->vkapi->compileGPUShader(core, slGLSL, source.c_str(), error.data(), errorSize),
                                                          ShaderFree{d->vkapi}};
    if (!shader)
        throw std::runtime_error{error.data()};
    std::size_t codeSize{};
    const std::uint32_t* code = d->vkapi->getGPUShaderCode(shader.get(), &codeSize);

    const VkShaderModuleCreateInfo moduleInfo{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = codeSize, .pCode = code};
    const VkComputePipelineCreateInfo pipelineInfo{.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                                   .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                             .pNext = &moduleInfo,
                                                             .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                                                             .pName = "main"},
                                                   .layout = d->pipelineLayout};
    if (vk.vkCreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &d->pipeline) != VK_SUCCESS)
        throw std::runtime_error{"failed to create the compute pipeline"};

    d->pool = d->vkapi->createGPUExecPool(core, vqCompute, error.data(), errorSize);
    if (!d->pool)
        throw std::runtime_error{error.data()};

    const std::array deps{VSFilterDependency{d->node.get(), rpStrictSpatial}};
    vsapi->createVideoFilterEx(
        out, "Deblock", vi, vulkanGetFrame, vulkanFree, fmParallel, ffGPUOutput, deps.data(), static_cast<int>(deps.size()), d.release(), core);
}
