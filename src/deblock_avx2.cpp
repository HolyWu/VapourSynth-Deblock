#include <concepts>
#include <cstdint>
#include <type_traits>

#include "deblock.h"

#define VCL_NAMESPACE vcl_avx2
#include "vectorclass/vectorclass.h"

using namespace VCL_NAMESPACE;

namespace {

template<typename T>
concept IntVector = std::same_as<T, Vec4i> || std::same_as<T, Vec8i>;

template<typename T>
concept FloatVector = std::same_as<T, Vec4f> || std::same_as<T, Vec8f>;

template<typename T>
concept Vector = IntVector<T> || FloatVector<T>;

// N samples of type T, one per lane.
template<Sample T, int N>
using Lanes = std::conditional_t<std::floating_point<T>, std::conditional_t<N == 4, Vec4f, Vec8f>, std::conditional_t<N == 4, Vec4i, Vec8i>>;

template<int N, Sample T>
inline Lanes<T, N> load(const PlaneView<T>& plane, int x, int y) noexcept {
    const auto src = plane.row(x, y, N);
    Lanes<T, N> v;
    if constexpr (std::same_as<T, std::uint8_t>) {
        if constexpr (N == 4)
            v.load_4uc(src.data());
        else
            v.load_8uc(src.data());
    } else if constexpr (std::same_as<T, std::uint16_t>) {
        if constexpr (N == 4)
            v.load_4us(src.data());
        else
            v.load_8us(src.data());
    } else {
        v.load(src.data());
    }
    return v;
}

template<Vector V, Sample T>
inline void store(V src, const PlaneView<T>& plane, int x, int y, [[maybe_unused]] int peak) noexcept {
    constexpr int n = V::size();
    const auto dst = plane.row(x, y, n);
    if constexpr (std::floating_point<T>) {
        src.store(dst.data());
    } else {
        Vec4i lo = zero_si128();
        Vec4i hi = zero_si128();
        if constexpr (n == 4) {
            lo = src;
        } else {
            lo = src.get_low();
            hi = src.get_high();
        }

        if constexpr (std::same_as<T, std::uint8_t>) {
            const auto result = compress_saturated_s2u(compress_saturated(lo, hi), zero_si128());
            if constexpr (n == 4)
                result.store_si32(dst.data());
            else
                result.storel(dst.data());
        } else {
            const auto result = min(compress_saturated_s2u(lo, hi), Vec8us{static_cast<std::uint16_t>(peak)});
            if constexpr (n == 4)
                result.storel(dst.data());
            else
                result.store(dst.data());
        }
    }
}

// Transposes the 4x4 matrix in each 128-bit lane.
template<Vector V>
inline void transpose(V& r0, V& r1, V& r2, V& r3) noexcept {
    if constexpr (V::size() == 4) {
        const V t0 = blend4<0, 4, 1, 5>(r0, r1);
        const V t1 = blend4<0, 4, 1, 5>(r2, r3);
        const V t2 = blend4<2, 6, 3, 7>(r0, r1);
        const V t3 = blend4<2, 6, 3, 7>(r2, r3);
        r0 = blend4<0, 1, 4, 5>(t0, t1);
        r1 = blend4<2, 3, 6, 7>(t0, t1);
        r2 = blend4<0, 1, 4, 5>(t2, t3);
        r3 = blend4<2, 3, 6, 7>(t2, t3);
    } else {
        const V t0 = blend8<0, 8, 1, 9, 4, 12, 5, 13>(r0, r1);
        const V t1 = blend8<0, 8, 1, 9, 4, 12, 5, 13>(r2, r3);
        const V t2 = blend8<2, 10, 3, 11, 6, 14, 7, 15>(r0, r1);
        const V t3 = blend8<2, 10, 3, 11, 6, 14, 7, 15>(r2, r3);
        r0 = blend8<0, 1, 8, 9, 4, 5, 12, 13>(t0, t1);
        r1 = blend8<2, 3, 10, 11, 6, 7, 14, 15>(t0, t1);
        r2 = blend8<0, 1, 8, 9, 4, 5, 12, 13>(t2, t3);
        r3 = blend8<2, 3, 10, 11, 6, 7, 14, 15>(t2, t3);
    }
}

// p2From maps the filtered q1 to p2, as the p2 of a vertical edge is the filtered q1 of the edge before it, possibly in the same vector.
template<IntVector V>
inline void deblockCore(std::invocable<V> auto p2From, V& p1, V& p0, V& q0, V& q1, V q2, const Params& params) noexcept {
    const V alpha = params.alpha;
    const V beta = params.beta;
    const V c0 = params.c0;
    const V c1 = params.c1;

    const auto mask = (abs(p0 - q0) < alpha) & (abs(p1 - p0) < beta) & (abs(q0 - q1) < beta);
    const auto aqMask = abs(q2 - q0) < beta;

    const V avg = (p0 + q0 + 1) >> 1;
    const V deltaq1 = min(max((q2 + avg - (q1 << 1)) >> 1, -c0), c0);
    const V q1New = select(mask & aqMask, q1 + deltaq1, q1);

    const V p2 = p2From(q1New);
    const auto apMask = abs(p2 - p0) < beta;

    const V c = c0 + select(apMask, c1, V{0}) + select(aqMask, c1, V{0});

    const V delta = min(max((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -c), c);
    const V deltap1 = min(max((p2 + avg - (p1 << 1)) >> 1, -c0), c0);

    p0 = select(mask, p0 + delta, p0);
    q0 = select(mask, q0 - delta, q0);
    p1 = select(mask & apMask, p1 + deltap1, p1);
    q1 = q1New;
}

template<FloatVector V>
inline void deblockCore(std::invocable<V> auto p2From, V& p1, V& p0, V& q0, V& q1, V q2, const Params& params) noexcept {
    const V alpha = normalize(params.alpha);
    const V beta = normalize(params.beta);
    const V c0 = normalize(params.c0);
    const V c1 = normalize(params.c1);

    const auto mask = (abs(p0 - q0) < alpha) & (abs(p1 - p0) < beta) & (abs(q0 - q1) < beta);
    const auto aqMask = abs(q2 - q0) < beta;

    const V avg = (p0 + q0) * 0.5f;
    const V deltaq1 = min(max((q2 + avg - q1 * 2.0f) * 0.5f, -c0), c0);
    const V q1New = select(mask & aqMask, q1 + deltaq1, q1);

    const V p2 = p2From(q1New);
    const auto apMask = abs(p2 - p0) < beta;

    const V c = c0 + select(apMask, c1, V{0.0f}) + select(aqMask, c1, V{0.0f});

    const V delta = min(max(((q0 - p0) * 4.0f + p1 - q1) * 0.125f, -c), c);
    const V deltap1 = min(max((p2 + avg - p1 * 2.0f) * 0.5f, -c0), c0);

    p0 = select(mask, p0 + delta, p0);
    q0 = select(mask, q0 - delta, q0);
    p1 = select(mask & apMask, p1 + deltap1, p1);
    q1 = q1New;
}

// Filters the horizontal edges of N / 4 blocks side by side.
template<int N, Sample T>
inline void deblockHorEdges(const PlaneView<T>& plane, int x, int y, const Params& params) noexcept {
    const auto p2 = load<N>(plane, x, y - 3);
    auto p1 = load<N>(plane, x, y - 2);
    auto p0 = load<N>(plane, x, y - 1);
    auto q0 = load<N>(plane, x, y);
    auto q1 = load<N>(plane, x, y + 1);
    const auto q2 = load<N>(plane, x, y + 2);

    deblockCore([p2](auto) { return p2; }, p1, p0, q0, q1, q2, params);

    store(p1, plane, x, y - 2, params.peak);
    store(p0, plane, x, y - 1, params.peak);
    store(q0, plane, x, y, params.peak);
    store(q1, plane, x, y + 1, params.peak);
}

// Filters the vertical edge at x, and the one at x + 4 in the high half for N = 8. The high half of carry is the p2 of edge x.
// Returns the filtered q1, whose high half is the p2 of the next edge.
template<int N, Sample T>
inline Lanes<T, N> deblockVerEdges(const PlaneView<T>& plane, int x, int y, Lanes<T, 8> carry, const Params& params) noexcept {
    using V = Lanes<T, N>;

    // No load reaches back to column x - 3: it would partly overlap the store of the edge before and stall.
    V p1 = load<N>(plane, x - 2, y);
    V p0 = load<N>(plane, x - 2, y + 1);
    V q0 = load<N>(plane, x - 2, y + 2);
    V q1 = load<N>(plane, x - 2, y + 3);
    transpose(p1, p0, q0, q1);

    V a0 = load<N>(plane, x - 1, y);
    V a1 = load<N>(plane, x - 1, y + 1);
    V a2 = load<N>(plane, x - 1, y + 2);
    V q2 = load<N>(plane, x - 1, y + 3);
    transpose(a0, a1, a2, q2);

    const auto p2From = [carry]([[maybe_unused]] V q1New) {
        if constexpr (N == 4)
            return carry.get_high();
        else
            return blend8<4, 5, 6, 7, 8, 9, 10, 11>(carry, q1New);
    };
    deblockCore(p2From, p1, p0, q0, q1, q2, params);
    const V q1New = q1;

    transpose(p1, p0, q0, q1);
    store(p1, plane, x - 2, y, params.peak);
    store(p0, plane, x - 2, y + 1, params.peak);
    store(q0, plane, x - 2, y + 2, params.peak);
    store(q1, plane, x - 2, y + 3, params.peak);
    return q1New;
}

// Column x of rows y to y + 3, in both halves.
template<Sample T>
inline Lanes<T, 8> loadColumn(const PlaneView<T>& plane, int x, int y) noexcept {
    auto r0 = load<4>(plane, x, y);
    auto r1 = load<4>(plane, x, y + 1);
    auto r2 = load<4>(plane, x, y + 2);
    auto r3 = load<4>(plane, x, y + 3);
    transpose(r0, r1, r2, r3);
    return {r0, r0};
}

} // namespace

// Same result as filterPlanes: the horizontal edges of a block row don't touch the columns that the vertical edges left of them read, so they all go first.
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
                auto carry = loadColumn(plane, 1, y);
                int x = 4;
                for (; x + 4 < width; x += 8)
                    carry = deblockVerEdges<8>(plane, x, y, carry, params);
                if (x < width)
                    deblockVerEdges<4>(plane, x, y, carry, params);
            }
        }
    }
}

template void filterAVX2<std::uint8_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterAVX2<std::uint16_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterAVX2<float>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
