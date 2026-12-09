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

extern "C" void diskann_hyperclock_drop_record(void* record);

const rocksdb::Cache::CacheItemHelper record_helper(
    rocksdb::CacheEntryRole::kMisc,
    [](void* record, rocksdb::MemoryAllocator*) {
        diskann_hyperclock_drop_record(record);
    });
}

extern "C" {
void* diskann_hyperclock_new(size_t records) {
    auto cache = rocksdb::HyperClockCacheOptions(
        records, 1, 0, true, nullptr, rocksdb::kDontChargeCacheMetadata)
        .MakeSharedCache();
    return cache ? new SharedCache(std::move(cache)) : nullptr;
}

void diskann_hyperclock_destroy(void* state) {
    delete static_cast<SharedCache*>(state);
}

size_t diskann_hyperclock_occupancy(const void* state) {
    return (*static_cast<const SharedCache*>(state))->GetOccupancyCount();
}

void* diskann_hyperclock_lookup(const void* state, uint32_t id, void** value) {
    const auto& cache = *static_cast<const SharedCache*>(state);
    const auto key = key_for(id);
    auto* handle = cache->Lookup(rocksdb::Slice(key.data(), key.size()));
    if (handle) {
        *value = cache->Value(handle);
    }
    return handle;
}

void diskann_hyperclock_release(const void* state, void* handle) {
    (*static_cast<const SharedCache*>(state))->Release(
        static_cast<rocksdb::Cache::Handle*>(handle));
}

void diskann_hyperclock_admit(const void* state, uint32_t id, void* value) {
    const auto key = key_for(id);
    const auto& cache = *static_cast<const SharedCache*>(state);
    const auto status = cache->Insert(
        rocksdb::Slice(key.data(), key.size()), value, &record_helper, 1);
    if (!status.ok()) {
        // Strict capacity can reject admissions when active handles pin entries.
        diskann_hyperclock_drop_record(value);
    }
}
}
