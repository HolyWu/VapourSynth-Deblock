#include <cstdint>

#define VCL_NAMESPACE vcl_avx2
#include "deblock_simd.h"

using namespace VCL_NAMESPACE;

// Same result as filterC: the horizontal edges of a block row don't touch the columns that the vertical edges left of them read, so they all go first.
template<Sample T>
void filterAVX2(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept {
    const Params params = d.params; // A local copy can't be aliased by sample stores.

    for (const auto [index, width, height] : d.planes) {
        const PlaneView<T> plane{dst, index, vsapi};

        for (int y = 0; y < height; y += 4) {
            if (y > 0) {
                int x = 0;
                for (; x + 4 < width; x += 8)
                    deblockHorEdges<8>(plane, x, y, params);
                if (x < width)
                    deblockHorEdges<4>(plane, x, y, params);
            }

            if (width > 4) {
                // The high half of carry is the p2 of edge x, the filtered q1 of edge x - 4.
                const auto column = loadColumn(plane, 1, y);
                Lanes<T, 8> carry{column, column};
                int x = 4;
                for (; x + 4 < width; x += 8)
                    carry = deblockVerEdges<8>(plane, x, y, [carry](auto q1New) { return blend8<4, 5, 6, 7, 8, 9, 10, 11>(carry, q1New); }, params);
                if (x < width)
                    deblockVerEdges<4>(plane, x, y, [carry](auto) { return carry.get_high(); }, params);
            }
        }
    }
}

template void filterAVX2<std::uint8_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterAVX2<std::uint16_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterAVX2<float>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
