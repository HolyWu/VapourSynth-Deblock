#ifndef DEBLOCK_DEBLOCK_H
#define DEBLOCK_DEBLOCK_H

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <VapourSynth4.h>

template<typename T>
concept Sample = std::same_as<T, std::uint8_t> || std::same_as<T, std::uint16_t> || std::same_as<T, float>;

struct VSFree {
    const VSAPI* vsapi{};

    void operator()(VSNode* node) const noexcept { vsapi->freeNode(node); }
    void operator()(VSMap* map) const noexcept { vsapi->freeMap(map); }
    void operator()(const VSFrame* frame) const noexcept { vsapi->freeFrame(frame); }
};

using NodePtr = std::unique_ptr<VSNode, VSFree>;

// In sample units for integer formats; float formats keep the 8-bit values for normalize().
struct Params {
    int alpha{};
    int beta{};
    int c0{};
    int c1{};
    int peak{};
};

struct DeblockData;

using Filter = void(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;

struct DeblockData {
    struct Plane {
        int index{};
        int width{};
        int height{};
    };

    NodePtr node;
    std::vector<Plane> planes;
    Params params;
    Filter* filter{};
};

// The SIMD TUs define VCL_NAMESPACE before including this header, so the linker can't swap in a copy of these helpers built for another instruction set.
#ifdef VCL_NAMESPACE
namespace VCL_NAMESPACE {
#endif

template<Sample T>
class PlaneView {
public:
    PlaneView(VSFrame* frame, int plane, const VSAPI* vsapi) noexcept
        : stride{vsapi->getStride(frame, plane) / std::ptrdiff_t{sizeof(T)}},
          samples{reinterpret_cast<T*>(vsapi->getWritePtr(frame, plane)), static_cast<std::size_t>(stride * vsapi->getFrameHeight(frame, plane))} {}

    T& operator()(int x, int y) const noexcept {
        return samples[offset(x, y)];
    }

    // The view whose sample (0, 0) is sample (x, y) of this one.
    PlaneView subview(int x, int y) const noexcept {
        return {stride, samples.subspan(offset(x, y))};
    }

    // The n samples of row y that start at column x.
    std::span<T> row(int x, int y, int n) const noexcept {
        return samples.subspan(offset(x, y), static_cast<std::size_t>(n));
    }

private:
    PlaneView(std::ptrdiff_t stride, std::span<T> samples) noexcept : stride{stride}, samples{samples} {}

    std::size_t offset(int x, int y) const noexcept {
        return static_cast<std::size_t>(y * stride + x);
    }

    std::ptrdiff_t stride;
    std::span<T> samples;
};

constexpr float normalize(int threshold) noexcept {
    return static_cast<float>(threshold) / std::numeric_limits<std::uint8_t>::max();
}

template<Sample T>
using EdgeFilter = void(const PlaneView<T>& plane, int x, int y, const Params& params) noexcept;

// Filters the edges between whole 4x4 blocks, each block's top edge before its left one, skipping the picture border.
template<Sample T, EdgeFilter<T>* horEdge, EdgeFilter<T>* verEdge>
void filterPlanes(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept {
    const Params params = d.params; // A local copy can't be aliased by sample stores.

    for (const auto [index, width, height] : d.planes) {
        const PlaneView<T> plane{dst, index, vsapi};

        for (int x = 4; x < width; x += 4)
            verEdge(plane, x, 0, params);

        for (int y = 4; y < height; y += 4) {
            horEdge(plane, 0, y, params);

            for (int x = 4; x < width; x += 4) {
                horEdge(plane, x, y, params);
                verEdge(plane, x, y, params);
            }
        }
    }
}

#ifdef VCL_NAMESPACE
} // namespace VCL_NAMESPACE
#endif

#ifdef DEBLOCK_X86
template<Sample T>
void filterSSE4(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;

template<Sample T>
void filterAVX2(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
#endif

#endif // DEBLOCK_DEBLOCK_H
