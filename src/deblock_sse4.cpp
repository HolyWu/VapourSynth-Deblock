#include <cstdint>

#define VCL_NAMESPACE vcl_sse4
#include "deblock_simd.h"

using namespace VCL_NAMESPACE;

// The edge order of filterAVX2, one block at a time.
template<Sample T>
void filterSSE4(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept {
    const Params params = d.params; // A local copy can't be aliased by sample stores.

    for (const auto [index, width, height] : d.planes) {
        const PlaneView<T> plane{dst, index, vsapi};

        for (int y = 0; y < height; y += 4) {
            if (y > 0)
                for (int x = 0; x < width; x += 4)
                    deblockHorEdges<4>(plane, x, y, params);

            if (width > 4) {
                auto p2 = loadColumn(plane, 1, y);
                for (int x = 4; x < width; x += 4)
                    p2 = deblockVerEdges<4>(plane, x, y, [p2](auto) { return p2; }, params);
            }
        }
    }
}

template void filterSSE4<std::uint8_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterSSE4<std::uint16_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterSSE4<float>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
