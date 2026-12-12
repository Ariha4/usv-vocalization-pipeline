// Proves the real-time path never touches the heap: every buffer is sized in the
// constructor, so feeding blocks (including the blocks that complete a frame and trigger
// filtering + FFT) performs zero allocations.
#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>
#include <vector>

#include "usv/detector.hpp"

namespace {
std::atomic<long> allocationCount{0};
}

// Replacing the global operator new lets the test count every heap allocation in the program.
void* operator new(std::size_t size) {
    ++allocationCount;
    if (void* memory = std::malloc(size == 0 ? 1 : size)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

TEST(RealTimePath, FeedingBlocksDoesNotAllocate) {
    const int sampleRate = 250000;
    std::vector<float> audio(3 * sampleRate);  // 3 s: five full frames
    for (std::size_t n = 0; n < audio.size(); ++n) {
        const bool inCall = n % sampleRate > 100000 && n % sampleRate < 115000;  // 60 ms call each second
        audio[n] = inCall ? 0.3f * static_cast<float>(std::sin(0.6283185307179586 * n)) : 0.0f;  // 25 kHz
    }
    usv::DetectorSettings settings;
    settings.onThreshold = 50.0;
    settings.offThreshold = 100.0;
    settings.ampThreshold = 1000.0;
    usv::StreamingDetector detector(settings);
    std::vector<usv::DetectedCall> calls;
    calls.reserve(16);

    const std::size_t blockSize = sampleRate / 100;  // 10 ms
    const long before = allocationCount.load();
    for (std::size_t first = 0; first + blockSize <= audio.size(); first += blockSize) {
        detector.feed(audio.data() + first, blockSize, calls);
    }
    const long after = allocationCount.load();

    EXPECT_EQ(after - before, 0);
    EXPECT_GE(calls.size(), 2u);  // frames really were analyzed, not skipped
}
