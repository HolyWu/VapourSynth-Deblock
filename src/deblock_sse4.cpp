#include <concepts>
#include <cstdint>

#include "deblock.h"

#define VCL_NAMESPACE vcl_sse4
#include "vectorclass/vectorclass.h"

using namespace VCL_NAMESPACE;

namespace {

template<typename T>
concept Vector = std::same_as<T, Vec4i> || std::same_as<T, Vec4f>;

template<Sample T>
inline auto load(const PlaneView<T>& plane, int x, int y) noexcept {
    const auto src = plane.row(x, y, 4);
    if constexpr (std::same_as<T, std::uint8_t>)
        return Vec4i{}.load_4uc(src.data());
    else if constexpr (std::same_as<T, std::uint16_t>)
        return Vec4i{}.load_4us(src.data());
    else
        return Vec4f{}.load(src.data());
}

template<Vector V, Sample T>
inline void store(V src, const PlaneView<T>& plane, int x, int y, [[maybe_unused]] int peak) noexcept {
    const auto dst = plane.row(x, y, 4);
    if constexpr (std::same_as<T, std::uint8_t>) {
        const auto result = compress_saturated_s2u(compress_saturated(src, zero_si128()), zero_si128());
        result.store_si32(dst.data());
    } else if constexpr (std::same_as<T, std::uint16_t>) {
        const auto result = compress_saturated_s2u(src, zero_si128());
        min(result, Vec8us{static_cast<std::uint16_t>(peak)}).storel(dst.data());
    } else {
        src.store(dst.data());
    }
}

template<Vector V>
inline void transpose(V& r0, V& r1, V& r2, V& r3) noexcept {
    const V t0 = blend4<0, 4, 1, 5>(r0, r1);
    const V t1 = blend4<0, 4, 1, 5>(r2, r3);
    const V t2 = blend4<2, 6, 3, 7>(r0, r1);
    const V t3 = blend4<2, 6, 3, 7>(r2, r3);
    r0 = blend4<0, 1, 4, 5>(t0, t1);
    r1 = blend4<2, 3, 6, 7>(t0, t1);
    r2 = blend4<0, 1, 4, 5>(t2, t3);
    r3 = blend4<2, 3, 6, 7>(t2, t3);
}

inline void deblockCore(Vec4i p2, Vec4i& p1, Vec4i& p0, Vec4i& q0, Vec4i& q1, Vec4i q2, const Params& params) noexcept {
    const Vec4i alpha = params.alpha;
    const Vec4i beta = params.beta;
    const Vec4i c0 = params.c0;
    const Vec4i c1 = params.c1;

    const auto mask = (abs(p0 - q0) < alpha) & (abs(p1 - p0) < beta) & (abs(q0 - q1) < beta);

    const auto apMask = abs(p2 - p0) < beta;
    const auto aqMask = abs(q2 - q0) < beta;

    const Vec4i c = c0 + select(apMask, c1, zero_si128()) + select(aqMask, c1, zero_si128());

    const Vec4i avg = (p0 + q0 + 1) >> 1;
    const Vec4i delta = min(max((((q0 - p0) << 2) + p1 - q1 + 4) >> 3, -c), c);
    const Vec4i deltap1 = min(max((p2 + avg - (p1 << 1)) >> 1, -c0), c0);
    const Vec4i deltaq1 = min(max((q2 + avg - (q1 << 1)) >> 1, -c0), c0);

    p0 = select(mask, p0 + delta, p0);
    q0 = select(mask, q0 - delta, q0);
    p1 = select(mask & apMask, p1 + deltap1, p1);
    q1 = select(mask & aqMask, q1 + deltaq1, q1);
}

inline void deblockCore(Vec4f p2, Vec4f& p1, Vec4f& p0, Vec4f& q0, Vec4f& q1, Vec4f q2, const Params& params) noexcept {
    const Vec4f alpha = normalize(params.alpha);
    const Vec4f beta = normalize(params.beta);
    const Vec4f c0 = normalize(params.c0);
    const Vec4f c1 = normalize(params.c1);

    const auto mask = (abs(p0 - q0) < alpha) & (abs(p1 - p0) < beta) & (abs(q0 - q1) < beta);

    const auto apMask = abs(p2 - p0) < beta;
    const auto aqMask = abs(q2 - q0) < beta;

    const Vec4f c = c0 + select(apMask, c1, zero_4f()) + select(aqMask, c1, zero_4f());

    const Vec4f avg = (p0 + q0) * 0.5f;
    const Vec4f delta = min(max(((q0 - p0) * 4.0f + p1 - q1) * 0.125f, -c), c);
    const Vec4f deltap1 = min(max((p2 + avg - p1 * 2.0f) * 0.5f, -c0), c0);
    const Vec4f deltaq1 = min(max((q2 + avg - q1 * 2.0f) * 0.5f, -c0), c0);

    p0 = select(mask, p0 + delta, p0);
    q0 = select(mask, q0 - delta, q0);
    p1 = select(mask & apMask, p1 + deltap1, p1);
    q1 = select(mask & aqMask, q1 + deltaq1, q1);
}

template<Sample T>
inline void deblockHorEdge(const PlaneView<T>& plane, int x, int y, const Params& params) noexcept {
    const auto p2 = load(plane, x, y - 3);
    auto p1 = load(plane, x, y - 2);
    auto p0 = load(plane, x, y - 1);
    auto q0 = load(plane, x, y);
    auto q1 = load(plane, x, y + 1);
    const auto q2 = load(plane, x, y + 2);

    deblockCore(p2, p1, p0, q0, q1, q2, params);

    store(p1, plane, x, y - 2, params.peak);
    store(p0, plane, x, y - 1, params.peak);
    store(q0, plane, x, y, params.peak);
    store(q1, plane, x, y + 1, params.peak);
}

template<Sample T>
inline void deblockVerEdge(const PlaneView<T>& plane, int x, int y, const Params& params) noexcept {
    auto a0 = load(plane, x - 3, y);
    auto a1 = load(plane, x - 3, y + 1);
    auto a2 = load(plane, x - 3, y + 2);
    auto a3 = load(plane, x - 3, y + 3);
    transpose(a0, a1, a2, a3);

    auto b0 = load(plane, x - 1, y);
    auto b1 = load(plane, x - 1, y + 1);
    auto b2 = load(plane, x - 1, y + 2);
    auto b3 = load(plane, x - 1, y + 3);
    transpose(b0, b1, b2, b3);

    const auto p2 = a0;
    auto p1 = a1;
    auto p0 = a2;
    auto q0 = a3;
    auto q1 = b2;
    const auto q2 = b3;

    deblockCore(p2, p1, p0, q0, q1, q2, params);

    transpose(p1, p0, q0, q1);
    store(p1, plane, x - 2, y, params.peak);
    store(p0, plane, x - 2, y + 1, params.peak);
    store(q0, plane, x - 2, y + 2, params.peak);
    store(q1, plane, x - 2, y + 3, params.peak);
}

} // namespace

template<Sample T>
void filterSSE4(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept {
    filterPlanes<T, deblockHorEdge<T>, deblockVerEdge<T>>(dst, d, vsapi);
}

template void filterSSE4<std::uint8_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterSSE4<std::uint16_t>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
template void filterSSE4<float>(VSFrame* dst, const DeblockData& d, const VSAPI* vsapi) noexcept;
