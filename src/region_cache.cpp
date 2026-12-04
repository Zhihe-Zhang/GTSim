// Effective-byte interval LRU for the region runner. This changes host data
// structures only; the Python ByteCache remains the independent reference.
#include <algorithm>
#include <cstdint>
#include <exception>
#include <iterator>
#include <list>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define REGION_EXPORT extern "C" __declspec(dllexport)
#else
#define REGION_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using U64 = std::uint64_t;
struct Entry { U64 allocation, start, end; bool dirty; };
using Order = std::list<Entry>;
using Iterator = Order::iterator;
struct Cache {
    U64 capacity, used = 0;
    Order order;
    std::map<U64, std::map<U64, Iterator>> index;
    std::vector<U64> output;
    explicit Cache(U64 size) : capacity(size) {
        if (!size) throw std::invalid_argument("zero cache capacity");
    }
    void insert(Entry entry, bool oldest = false) {
        auto at = order.insert(oldest ? order.begin() : order.end(), entry);
        index[entry.allocation].emplace(entry.start, at);
        used += entry.end - entry.start;
    }
    void remove(Iterator at) {
        auto allocation = index.find(at->allocation);
        allocation->second.erase(at->start);
        if (allocation->second.empty()) index.erase(allocation);
        used -= at->end - at->start;
        order.erase(at);
    }
    void cut(U64 allocation, U64 address) {
        auto found = index.find(allocation);
        if (found == index.end()) return;
        auto after = found->second.upper_bound(address);
        if (after == found->second.begin()) return;
        auto at = std::prev(after)->second;
        Entry value = *at;
        if (value.start < address && address < value.end) {
            remove(at);
            insert({allocation, value.start, address, value.dirty});
            insert({allocation, address, value.end, value.dirty});
        }
    }
    std::vector<Entry> probe(U64 allocation, const U64* ranges, U64 count, bool dirty) {
        std::vector<Entry> missing;
        for (U64 n = 0; n < count; ++n) {
            U64 begin = ranges[2*n], end = ranges[2*n+1], cursor = begin;
            if (begin >= end) throw std::invalid_argument("invalid cache range");
            if (dirty) { cut(allocation, begin); cut(allocation, end); }
            auto found = index.find(allocation);
            if (found != index.end()) {
                auto at = found->second.lower_bound(begin);
                if (at != found->second.begin()) --at;
                for (; at != found->second.end() && at->first < end; ++at) {
                    auto value = at->second;
                    if (value->end <= cursor) continue;
                    if (value->start > cursor)
                        missing.push_back({allocation, cursor, std::min(value->start, end), false});
                    cursor = std::min(end, value->end);
                    order.splice(order.end(), order, value);
                    if (dirty) value->dirty = true;
                }
            }
            if (cursor < end) missing.push_back({allocation, cursor, end, false});
        }
        return missing;
    }
    void append(const Entry& value) {
        output.insert(output.end(), {value.allocation, value.start, value.end});
    }
    void operate(int operation, U64 allocation, const U64* ranges, U64 count, bool dirty) {
        output.clear();
        if (operation == 0) {
            for (const auto& value : probe(allocation, ranges, count, dirty)) append(value);
        } else if (operation == 1) {
            auto missing = probe(allocation, ranges, count, dirty);
            for (auto value : missing) {
                const U64 size = value.end - value.start;
                if (size > capacity) throw std::invalid_argument("cache fill exceeds capacity");
                while (used > capacity - size) {
                    Entry victim = order.front();
                    const U64 stop = victim.start + std::min(victim.end-victim.start, used-(capacity-size));
                    remove(order.begin());
                    if (stop < victim.end) insert({victim.allocation, stop, victim.end, victim.dirty}, true);
                    victim.end = stop;
                    if (victim.dirty) append(victim);
                }
                value.dirty = dirty;
                insert(value);
            }
        } else if (operation == 2) {
            for (U64 n = 0; n < count; ++n) {
                U64 begin = ranges[2*n], end = ranges[2*n+1];
                if (begin >= end) throw std::invalid_argument("invalid invalidation range");
                cut(allocation, begin); cut(allocation, end);
                auto found = index.find(allocation);
                if (found == index.end()) continue;
                std::vector<Iterator> victims;
                for (auto at = found->second.lower_bound(begin); at != found->second.end() && at->first < end; ++at)
                    victims.push_back(at->second);
                for (auto at : victims) remove(at);
            }
        } else if (operation == 3) {
            for (const auto& value : order) {
                append(value);
                output.push_back(value.dirty);
            }
        } else throw std::invalid_argument("unknown cache operation");
    }
};
thread_local std::string error;
}

REGION_EXPORT int gtsim_region_cache_abi() { return 1; }
REGION_EXPORT const char* gtsim_region_cache_error() { return error.c_str(); }
REGION_EXPORT void* gtsim_region_cache_new(U64 capacity) {
    try { return new Cache(capacity); }
    catch (const std::exception& e) { error=e.what(); return nullptr; }
}
REGION_EXPORT void gtsim_region_cache_delete(void* cache) { delete static_cast<Cache*>(cache); }
REGION_EXPORT U64 gtsim_region_cache_used(void* cache) { return static_cast<Cache*>(cache)->used; }
REGION_EXPORT U64 gtsim_region_cache_dirty(void* cache) {
    U64 result=0;
    for (const auto& value : static_cast<Cache*>(cache)->order)
        if (value.dirty) result += value.end-value.start;
    return result;
}
REGION_EXPORT int gtsim_region_cache_operate(void* cache, int operation, U64 allocation,
        const U64* ranges, U64 count, int dirty, const U64** output, U64* length) {
    try {
        auto& state=*static_cast<Cache*>(cache);
        state.operate(operation, allocation, ranges, count, dirty != 0);
        *output=state.output.data(); *length=state.output.size();
        return 0;
    } catch (const std::exception& e) { error=e.what(); return -1; }
}
