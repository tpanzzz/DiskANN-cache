/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

#include <array>
#include <cstdint>
#include <cstring>

#include <rocksdb/advanced_cache.h>

namespace {
using SharedCache = std::shared_ptr<rocksdb::Cache>;
using Key = std::array<char, 16>;

Key key_for(uint32_t id) {
    Key key{};
    std::memcpy(key.data(), &id, sizeof(id));
    return key;
}

// Each cache owns one Rust record type. Destroy the cache before its helper.
struct State {
    const rocksdb::Cache::CacheItemHelper helper;
    SharedCache cache;
};
}

extern "C" {
void* diskann_hyperclock_new(size_t records, rocksdb::Cache::DeleterFn destroy) {
    auto cache = rocksdb::HyperClockCacheOptions(
        records, 1, 0, true, nullptr, rocksdb::kDontChargeCacheMetadata)
        .MakeSharedCache();
    return cache ? new State{rocksdb::Cache::CacheItemHelper(rocksdb::CacheEntryRole::kMisc, destroy), std::move(cache)} : nullptr;
}

void diskann_hyperclock_destroy(void* state) {
    delete static_cast<State*>(state);
}

size_t diskann_hyperclock_occupancy(const void* state) {
    return static_cast<const State*>(state)->cache->GetOccupancyCount();
}

void* diskann_hyperclock_lookup(const void* state, uint32_t id, void** value) {
    const auto& cache = static_cast<const State*>(state)->cache;
    const auto key = key_for(id);
    auto* handle = cache->Lookup(rocksdb::Slice(key.data(), key.size()));
    if (handle) {
        *value = cache->Value(handle);
    }
    return handle;
}

void diskann_hyperclock_release(const void* state, void* handle) {
    static_cast<const State*>(state)->cache->Release(
        static_cast<rocksdb::Cache::Handle*>(handle));
}

void diskann_hyperclock_admit(const void* state, uint32_t id, void* value) {
    const auto key = key_for(id);
    const auto& cache = static_cast<const State*>(state)->cache;
    const auto& record_helper = static_cast<const State*>(state)->helper;
    const auto status = cache->Insert(
        rocksdb::Slice(key.data(), key.size()), value, &record_helper, 1);
    if (!status.ok()) {
        // Strict capacity can reject admissions when active handles pin entries.
        record_helper.del_cb(value, nullptr);
    }
}
}
