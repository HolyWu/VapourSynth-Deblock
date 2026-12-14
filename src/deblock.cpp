/*
    VapourSynth port by HolyWu

    DeBlock plugin for Avisynth 2.5 - takes a clip, and deblock it using H264 deblocking
    Copyright(c)2004 Manao as a function in MVTools v.0.9.6.2
    Copyright(c)2006 Alexander Balakhnin aka Fizick - separate plugin, YUY2 support

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with this program; if not, write to the Free Software Foundation, Inc.,
    51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
*/

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <VSHelper4.h>

#include "deblock.h"

#ifdef DEBLOCK_X86
#include "vectorclass/instrset.h"
#endif

using namespace std::string_literals;

namespace {

constexpr int quantDefault = 25;
constexpr int quantMax = 60; // generalized by Fizick (was max=51)

constexpr std::array alphas{
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 4, 4,
    5, 6, 7, 8, 9, 10,
    12, 13, 15, 17, 20,
    22, 25, 28, 32, 36,
    40, 45, 50, 56, 63,
    71, 80, 90, 101, 113,
    127, 144, 162, 182,
    203, 226, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255 // added by Fizick
};

constexpr std::array betas{
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 2, 2,
    2, 3, 3, 3, 3, 4,
    4, 4, 6, 6,
    7, 7, 8, 8, 9, 9,
    10, 10, 11, 11, 12,
    12, 13, 13, 14, 14,
    15, 15, 16, 16, 17,
    17, 18, 18,
    19, 20, 21, 22, 23, 24, 25, 26, 27 // added by Fizick
};

constexpr std::array cs{
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 1, 1,
    1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 3,
    3, 3, 4, 4, 5, 5,
    6, 7, 8, 8, 10,
    11, 12, 13, 15, 17,
    19, 21, 23, 25, 27, 29, 31, 33, 35 // added by Fizick for really strong deblocking :)
};

// The instruction sets go in ascending order, so that selectFilter can compare them.
enum class Opt { autoDetect, c, sse42, avx2 };
constexpr int optMax = static_cast<int>(Opt::avx2);

using MapPtr = std::unique_ptr<VSMap, VSFree>;

template<std::unsigned_integral T>
inline void deblockCore(T p2, T& p1, T& p0, T& q0, T& q1, T q2, const Params& params) noexcept {
    const int alpha = params.alpha;
    const int beta = params.beta;
    const int c0 = params.c0;
    const int c1 = params.c1;

    if (std::abs(p0 - q0) < alpha && std::abs(p1 - p0) < beta && std::abs(q0 - q1) < beta) {
        const int ap = std::abs(p2 - p0);
        const int aq = std::abs(q2 - q0);

        int c = c0;
        if (ap < beta)
            c += c1;
        if (aq < beta)
            c += c1;

        const int avg = (p0 + q0 + 1) >> 1;
        const int delta = std::clamp((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -c, c);
        const int deltap1 = std::clamp((p2 + avg - (p1 << 1)) >> 1, -c0, c0);
        const int deltaq1 = std::clamp((q2 + avg - (q1 << 1)) >> 1, -c0, c0);

        p0 = static_cast<T>(std::clamp(p0 + delta, 0, params.peak));
        q0 = static_cast<T>(std::clamp(q0 - delta, 0, params.peak));
        if (ap < beta)
            p1 = static_cast<T>(p1 + deltap1);
        if (aq < beta)
            q1 = static_cast<T>(q1 + deltaq1);
    }
}

inline void deblockCore(float p2, float& p1, float& p0, float& q0, float& q1, float q2, const Params& params) noexcept {
    const float alpha = normalize(params.alpha);
    const float beta = normalize(params.beta);
    const float c0 = normalize(params.c0);
    const float c1 = normalize(params.c1);

    if (std::abs(p0 - q0) < alpha && std::abs(p1 - p0) < beta && std::abs(q0 - q1) < beta) {
        const float ap = std::abs(p2 - p0);
        const float aq = std::abs(q2 - q0);

        float c = c0;
        if (ap < beta)
            c += c1;
        if (aq < beta)
            c += c1;

        const float avg = (p0 + q0) * 0.5f;
        const float delta = std::clamp(((q0 - p0) * 4.0f + p1 - q1) * 0.125f, -c, c);
        const float deltap1 = std::clamp((p2 + avg - p1 * 2.0f) * 0.5f, -c0, c0);
        const float deltaq1 = std::clamp((q2 + avg - q1 * 2.0f) * 0.5f, -c0, c0);

        p0 += delta;
        q0 -= delta;
        if (ap < beta)
            p1 += deltap1;
        if (aq < beta)
            q1 += deltaq1;
    }
}

template<Sample T>
inline void deblockHorEdge(const PlaneView<T>& plane, int x, int y, const Params& params) noexcept {
    const auto edge = plane.subview(x, y - 3);
    // Clang's full unroll of this loop slows the float path down.
    if constexpr (std::floating_point<T>) {
#pragma GCC unroll 1
        for (int i = 0; i < 4; i++)
            deblockCore(edge(i, 0), edge(i, 1), edge(i, 2), edge(i, 3), edge(i, 4), edge(i, 5), params);
    } else {
        for (int i = 0; i < 4; i++)
            deblockCore(edge(i, 0), edge(i, 1), edge(i, 2), edge(i, 3), edge(i, 4), edge(i, 5), params);
    }
}

template<Sample T>
inline void deblockVerEdge(const PlaneView<T>& plane, int x, int y, const Params& params) noexcept {
    const auto edge = plane.subview(x - 3, y);
    // Clang's full unroll of this loop slows the float path down.
    if constexpr (std::floating_point<T>) {
#pragma GCC unroll 1
        for (int j = 0; j < 4; j++)
            deblockCore(edge(0, j), edge(1, j), edge(2, j), edge(3, j), edge(4, j), edge(5, j), params);
    } else {
        for (int j = 0; j < 4; j++)
            deblockCore(edge(0, j), edge(1, j), edge(2, j), edge(3, j), edge(4, j), edge(5, j), params);
    }
}

// Filters the edges between whole 4x4 blocks, each block's top edge before its left one, skipping the picture border.
template<Sample T>
void filterC(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept {
    const Params params = d.params; // A local copy can't be aliased by sample stores.

    for (const auto [index, width, height] : d.planes) {
        const PlaneView<T> plane{dst, index, vsapi};

        for (int x = 4; x < width; x += 4)
            deblockVerEdge(plane, x, 0, params);

        for (int y = 4; y < height; y += 4) {
            deblockHorEdge(plane, 0, y, params);

            for (int x = 4; x < width; x += 4) {
                deblockHorEdge(plane, x, y, params);
                deblockVerEdge(plane, x, y, params);
            }
        }
    }
}

template<Sample T>
Filter* filterFor(Opt opt) noexcept {
    switch (opt) {
#ifdef DEBLOCK_X86
    case Opt::sse42:
        return filterSSE4<T>;
    case Opt::avx2:
        return filterAVX2<T>;
#endif
    default:
        return filterC<T>;
    }
}

NodePtr invoke(VSCore* core, const VSAPI* vsapi, const char* pluginID, const char* function, const VSMap* args) {
    const MapPtr ret{vsapi->invoke(vsapi->getPluginByID(pluginID, core), function, args), VSFree{vsapi}};
    if (const char* error = vsapi->mapGetError(ret.get()))
        throw std::runtime_error{error};
    return NodePtr{vsapi->mapGetNode(ret.get(), "clip", 0, nullptr), VSFree{vsapi}};
}

const VSFrame* VS_CC deblockGetFrame(int n, int activationReason, void* instanceData, void**, VSFrameContext* frameCtx, VSCore* core,
                                     const VSAPI* vsapi) noexcept {
    const auto* d = static_cast<const DeblockData*>(instanceData);

    switch (activationReason) {
    case arInitial:
        vsapi->requestFrameFilter(n, d->node.get(), frameCtx);
        break;
    case arAllFramesReady: {
        const FramePtr src{vsapi->getFrameFilter(n, d->node.get(), frameCtx), VSFree{vsapi}};
        VSFrame* dst = vsapi->copyFrame(src.get(), core);

        d->filter(dst, *d, vsapi);

        return dst;
    }
    default:
        break;
    }

    return nullptr;
}

void VS_CC deblockFree(void* instanceData, VSCore*, const VSAPI*) noexcept {
    delete static_cast<DeblockData*>(instanceData);
}

std::array<bool, 3> selectPlanes(const VSMap* in, int numPlanes, const VSAPI* vsapi) {
    const int numPlaneArgs = vsapi->mapNumElements(in, "planes");

    std::array<bool, 3> process{};
    process.fill(numPlaneArgs <= 0);

    for (int i = 0; i < numPlaneArgs; i++) {
        const int plane = vsapi->mapGetIntSaturated(in, "planes", i, nullptr);

        if (plane < 0 || plane >= numPlanes)
            throw std::runtime_error{"plane index out of range"};

        if (process.at(plane))
            throw std::runtime_error{"plane specified twice"};

        process.at(plane) = true;
    }

    return process;
}

Params makeParams(const VSMap* in, const VSVideoFormat& format, const VSAPI* vsapi) {
    int err{};
    const int quantArg = vsapi->mapGetIntSaturated(in, "quant", 0, &err);
    const int quant = err ? quantDefault : quantArg;

    if (quant < 0 || quant > quantMax)
        throw std::runtime_error{"quant must be an integer in [0, " + std::to_string(quantMax) + "]"};

    const int aOffset = vsapi->mapGetIntSaturated(in, "aoffset", 0, &err);
    const int bOffset = vsapi->mapGetIntSaturated(in, "boffset", 0, &err);
    const int aIndex = quant + std::clamp(aOffset, -quant, quantMax - quant);
    const int bIndex = quant + std::clamp(bOffset, -quant, quantMax - quant);
    const bool isInteger = format.sampleType == stInteger;
    const int scale = isInteger ? 1 << (format.bitsPerSample - std::numeric_limits<std::uint8_t>::digits) : 1;

    return {
        .alpha = alphas.at(aIndex) * scale,
        .beta = betas.at(bIndex) * scale,
        .c0 = cs.at(aIndex) * scale,
        .c1 = scale,
        .peak = isInteger ? (1 << format.bitsPerSample) - 1 : 0,
    };
}

Filter* selectFilter(const VSMap* in, int bytesPerSample, const VSAPI* vsapi) {
    int err{};
    const int optArg = vsapi->mapGetIntSaturated(in, "opt", 0, &err);

    if (optArg < 0 || optArg > optMax)
        throw std::runtime_error{"opt must be an integer in [0, " + std::to_string(optMax) + "]"};

    auto opt = static_cast<Opt>(optArg);

#ifdef DEBLOCK_X86
    static const Opt supported = [] {
        constexpr int sse42Level = 6;
        constexpr int avx2Level = 8;
        const int level = instrset_detect();
        if (level >= avx2Level && hasFMA3())
            return Opt::avx2;
        return level >= sse42Level ? Opt::sse42 : Opt::c;
    }();
    constexpr auto unsupportedError = "opt selects an instruction set this CPU does not support";
#else
    constexpr Opt supported = Opt::c;
    constexpr auto unsupportedError = "opt selects an instruction set this build does not include";
#endif
    if (opt > supported)
        throw std::runtime_error{unsupportedError};

    if (opt == Opt::autoDetect)
        opt = supported;

    switch (bytesPerSample) {
    case 1:
        return filterFor<std::uint8_t>(opt);
    case 2:
        return filterFor<std::uint16_t>(opt);
    default:
        return filterFor<float>(opt);
    }
}

NodePtr pad(NodePtr node, int width, int height, VSCore* core, const VSAPI* vsapi) {
    const MapPtr args{vsapi->createMap(), VSFree{vsapi}};
    vsapi->mapSetNode(args.get(), "clip", node.get(), maReplace);
    node = invoke(core, vsapi, VSH_STD_PLUGIN_ID, "RemoveFrameProps", args.get());

    vsapi->mapSetNode(args.get(), "clip", node.get(), maReplace);
    vsapi->mapSetInt(args.get(), "width", width, maReplace);
    vsapi->mapSetInt(args.get(), "height", height, maReplace);
    vsapi->mapSetFloat(args.get(), "src_width", width, maReplace);
    vsapi->mapSetFloat(args.get(), "src_height", height, maReplace);
    return invoke(core, vsapi, VSH_RESIZE_PLUGIN_ID, "Point", args.get());
}

void unpad(const VSMap* in, VSMap* out, int padWidth, int padHeight, VSCore* core, const VSAPI* vsapi) {
    const MapPtr args{vsapi->createMap(), VSFree{vsapi}};
    vsapi->mapConsumeNode(args.get(), "clip", vsapi->mapGetNode(out, "clip", 0, nullptr), maReplace);
    vsapi->clearMap(out);
    vsapi->mapSetInt(args.get(), "right", padWidth, maReplace);
    vsapi->mapSetInt(args.get(), "bottom", padHeight, maReplace);
    const NodePtr cropped = invoke(core, vsapi, VSH_STD_PLUGIN_ID, "Crop", args.get());

    vsapi->clearMap(args.get());
    vsapi->mapSetNode(args.get(), "clip", cropped.get(), maReplace);
    vsapi->mapConsumeNode(args.get(), "prop_src", vsapi->mapGetNode(in, "clip", 0, nullptr), maReplace);
    vsapi->mapConsumeNode(out, "clip", invoke(core, vsapi, VSH_STD_PLUGIN_ID, "CopyFrameProps", args.get()).release(), maReplace);
}

void VS_CC deblockCreate(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) noexcept {
    try {
        auto d = std::make_unique<DeblockData>();

        d->node = NodePtr{vsapi->mapGetNode(in, "clip", 0, nullptr), VSFree{vsapi}};
        const VSVideoInfo* vi = vsapi->getVideoInfo(d->node.get());
        const bool gpu = vsapi->getNodeResidency(d->node.get()) == nrGPU;

        if (!vsh::isConstantVideoFormat(vi) ||
            (vi->format.sampleType == stInteger && vi->format.bitsPerSample > 16) ||
            (vi->format.sampleType == stFloat && vi->format.bitsPerSample != 32 && !gpu))
            throw std::runtime_error{gpu ? "only 8-16 bit integer and 16/32 bit float with constant format and dimensions supported"
                                         : "only 8-16 bit integer and 32 bit float with constant format and dimensions supported"};

        const auto process = selectPlanes(in, vi->format.numPlanes, vsapi);
        d->params = makeParams(in, vi->format, vsapi);

        constexpr int padMultiple = 8;
        const int padWidth = (padMultiple - vi->width % padMultiple) % padMultiple;
        const int padHeight = (padMultiple - vi->height % padMultiple) % padMultiple;

        for (int plane = 0; plane < vi->format.numPlanes; plane++) {
            const int ssW = plane ? vi->format.subSamplingW : 0;
            const int ssH = plane ? vi->format.subSamplingH : 0;
            const int width = std::min(vi->width >> ssW, ((vi->width + padWidth) >> ssW) & ~3);
            const int height = std::min(vi->height >> ssH, ((vi->height + padHeight) >> ssH) & ~3);

            if (process.at(plane) && width && height)
                d->planes.push_back({plane, width, height});
        }

        if (gpu) {
            createVulkanFilter(std::move(d->node), std::move(d->planes), d->params, out, core, vsapi);
            return;
        }

        d->filter = selectFilter(in, vi->format.bytesPerSample, vsapi);

        const bool padded = padWidth || padHeight;

        if (padded) {
            if (vi->format.subSamplingW > 2 || vi->format.subSamplingH > 2)
                throw std::runtime_error{"subsampling greater than 4x requires mod 8 width and height"};

            d->node = pad(std::move(d->node), vi->width + padWidth, vi->height + padHeight, core, vsapi);
            vi = vsapi->getVideoInfo(d->node.get());
        }

        const std::array deps{VSFilterDependency{d->node.get(), rpStrictSpatial}};
        vsapi->createVideoFilter(out, "Deblock", vi, deblockGetFrame, deblockFree, fmParallel, deps.data(), static_cast<int>(deps.size()), d.release(), core);

        if (padded)
            unpad(in, out, padWidth, padHeight, core, vsapi);
    } catch (const std::runtime_error& error) {
        vsapi->mapSetError(out, ("Deblock: "s + error.what()).c_str());
    }
}

} // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) noexcept {
    vspapi->configPlugin("com.holywu.deblock",
                         "deblock",
                         "Reduces the blockiness of the image using the deblocking filter from h264",
                         VS_MAKE_VERSION(DEBLOCK_VERSION_MAJOR, DEBLOCK_VERSION_MINOR),
                         VAPOURSYNTH_API_VERSION,
                         0,
                         plugin);

    vspapi->registerFunction("Deblock",
                             "clip:vnode:all;quant:int:opt;aoffset:int:opt;boffset:int:opt;planes:int[]:opt;opt:int:opt;",
                             "clip:vnode:all;",
                             deblockCreate,
                             nullptr,
                             plugin);
}
