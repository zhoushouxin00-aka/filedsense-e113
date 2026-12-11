#pragma once

#include <cstdint>

namespace e113_reverse_silu_bias_layout {
inline constexpr int kWidth = 512;
inline constexpr int kParts = 330;
#ifdef E113_REVERSE_SILU_BIAS_OWNED
inline constexpr int64_t kPrefixRows = kParts;
#else
inline constexpr int64_t kPrefixRows = 1;
#endif
inline constexpr int64_t kOffset = kPrefixRows * kWidth;
} // namespace e113_reverse_silu_bias_layout
