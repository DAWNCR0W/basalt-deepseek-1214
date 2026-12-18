#pragma once

#include "basalt/ngram/ple_reader.hpp"

namespace basalt::ngram {

inline constexpr uint32_t kPleStandardInflight = 1024;
inline constexpr uint32_t kPleDeepInflight = 4096;

// DeepSeek41 has one 256-value super-block per row. The page planner uses byte
// offsets, including when a row's low two address bits are nonzero.
constexpr bool supports_tuned_ple(uint32_t row_bytes) noexcept {
    return row_bytes == 50 || row_bytes == 64 || row_bytes == 110 || row_bytes == 176;
}

constexpr size_t ple_slab_bytes(uint32_t depth) {
    return (size_t) depth * PAGE;
}

/// Opens the same exact reader with a larger slot bound for the private DeepSeek experiment.
bool open_ple_deep_queue(PleReader& reader, const std::string& path, uint64_t table_offset, uint64_t n_rows,
                         uint32_t max_inflight, uint64_t cache_rows, std::string& err, uint32_t row_bytes, const RowLayout& layout = {});
bool open_ple_tuned(PleReader& reader, const std::string& path, uint64_t table_offset, uint64_t n_rows,
                    uint32_t max_inflight, uint64_t cache_rows, std::string& err, uint32_t row_bytes,
                    int workers, bool uncached, const RowLayout& layout = {});

}  // namespace basalt::ngram
