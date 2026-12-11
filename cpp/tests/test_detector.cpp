// Detection steps on hand-built envelopes, and the streaming detector on synthetic recordings:
// low-level noise with 25 kHz tone bursts ("calls") at known times, fed in small blocks.
#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "usv/detector.hpp"

namespace {

constexpr int kSampleRate = 250000;
constexpr double kPi = 3.14159265358979323846;

struct PlantedCall {
    double start;
    double length;
};

// 2.48 and 3.49 straddle the half-frame hops at 2.5 s and 3.5 s; 4.75 ends inside the guard
// zone of the frame that ends at 5.0 s. Same layout as tests/test_live.py.
const std::vector<PlantedCall> kCalls = {{1.20, 0.05}, {2.48, 0.06}, {3.49, 0.04}, {4.75, 0.05}, {6.30, 0.08}};

std::vector<float> makeRecording(double seconds, const std::vector<PlantedCall>& calls, unsigned seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> noise(0.0f, 0.01f);
    std::vector<float> audio(static_cast<std::size_t>(seconds * kSampleRate));
    for (float& sample : audio) sample = noise(generator);
    for (const PlantedCall& call : calls) {
        const std::size_t first = static_cast<std::size_t>(call.start * kSampleRate);
        const std::size_t count = static_cast<std::size_t>(call.length * kSampleRate);
        for (std::size_t n = 0; n < count; ++n) {
            audio[first + n] += 0.3f * static_cast<float>(std::sin(2.0 * kPi * 25000.0 * n / kSampleRate));
        }
    }
    return audio;
}

// Calibrate on the first 2 s of session audio (one call included), as in a real session,
// with the multipliers from default_params/ (on 1, off 0.5, amp 1.5).
usv::DetectorSettings calibratedSettings(const std::vector<float>& audio) {
    usv::DetectorSettings settings;
    const usv::Thresholds thresholds = usv::calibrateThresholds(audio.data(), 2 * kSampleRate, kSampleRate,
                                                                settings.freqLowHz, settings.freqHighHz, 1.0, 0.5, 1.5);
    settings.onThreshold = thresholds.on;
    settings.offThreshold = thresholds.off;
    settings.ampThreshold = thresholds.amp;
    return settings;
}

usv::StreamingDetector makeDetector(const std::vector<float>& audio) {
    return usv::StreamingDetector(calibratedSettings(audio));
}

std::vector<usv::DetectedCall> stream(usv::StreamingDetector& detector, const std::vector<float>& audio,
                                      double blockSeconds) {
    const std::size_t blockSize = static_cast<std::size_t>(blockSeconds * kSampleRate);
    std::vector<usv::DetectedCall> calls;
    for (std::size_t first = 0; first < audio.size(); first += blockSize) {
        const std::size_t count = std::min(blockSize, audio.size() - first);
        detector.feed(audio.data() + first, count, calls);
    }
    detector.flush(calls);
    return calls;
}

}  // namespace

TEST(Detection, OnsetNeedsAQuietWindowBeforeIt) {
    std::vector<double> derivative(50, 0.0);
    derivative[20] = 2.0;
    derivative[22] = 2.0;  // within 5 ms of the first spike: not a new onset
    std::vector<std::uint8_t> isOnset;
    usv::findOnsets(derivative, 5, 0.5, isOnset);
    for (std::size_t i = 0; i < isOnset.size(); ++i) EXPECT_EQ(isOnset[i], i == 20 ? 1 : 0) << i;
}

TEST(Detection, OffsetIsLastSampleAboveThreshold) {
    std::vector<double> envelope(50, 0.0);
    for (int i = 0; i < 20; ++i) envelope[static_cast<std::size_t>(i)] = 2.0;
    std::vector<std::uint8_t> isOffset;
    usv::findOffsets(envelope, 5, 0.5, isOffset);
    for (std::size_t i = 0; i < isOffset.size(); ++i) EXPECT_EQ(isOffset[i], i == 19 ? 1 : 0) << i;
}

TEST(Detection, PairsKeepOnlyCallsLoudEnough) {
    // Two plateaus: 20-49 ms at 2.0 (a call) and 100-129 ms at 0.2 (too quiet for amp 1.0).
    std::vector<double> envelope(160, 0.0);
    for (int i = 20; i < 50; ++i) envelope[static_cast<std::size_t>(i)] = 2.0;
    for (int i = 100; i < 130; ++i) envelope[static_cast<std::size_t>(i)] = 0.2;
    std::vector<double> derivative(envelope.size(), 0.0);
    for (std::size_t i = 1; i + 1 < envelope.size(); ++i) derivative[i] = (envelope[i + 1] - envelope[i - 1]) / 2;

    std::vector<std::uint8_t> isOnset, isOffset;
    std::vector<usv::IndexPair> pairs;
    usv::findOnsets(derivative, 5, 0.05, isOnset);
    usv::findOffsets(envelope, 5, 0.1, isOffset);
    usv::pairCalls(envelope, isOnset, isOffset, 1.0, pairs);

    ASSERT_EQ(pairs.size(), 1u);  // same as verify_usv: [(0.019, 0.049)]
    EXPECT_EQ(pairs[0].start, 19u);
    EXPECT_EQ(pairs[0].stop, 49u);
}

TEST(StreamingDetector, DetectsEveryCallOnce) {
    const std::vector<float> audio = makeRecording(7.0, kCalls, 0);
    usv::StreamingDetector detector = makeDetector(audio);
    const std::vector<usv::DetectedCall> calls = stream(detector, audio, 0.01);

    ASSERT_EQ(calls.size(), kCalls.size());
    for (std::size_t i = 0; i < kCalls.size(); ++i) {
        EXPECT_NEAR(calls[i].startSeconds, kCalls[i].start, 0.01) << "call " << i;
        EXPECT_NEAR(calls[i].stopSeconds, kCalls[i].start + kCalls[i].length, 0.015) << "call " << i;
    }
}

TEST(StreamingDetector, BlockSizeDoesNotChangeResults) {
    const std::vector<float> audio = makeRecording(7.0, kCalls, 0);
    usv::StreamingDetector smallBlocks = makeDetector(audio);
    usv::StreamingDetector largeBlocks = makeDetector(audio);
    const std::vector<usv::DetectedCall> small = stream(smallBlocks, audio, 0.007);
    const std::vector<usv::DetectedCall> large = stream(largeBlocks, audio, 1.7);  // bigger than a frame

    ASSERT_EQ(small.size(), large.size());
    for (std::size_t i = 0; i < small.size(); ++i) {
        EXPECT_EQ(small[i].startSeconds, large[i].startSeconds);
        EXPECT_EQ(small[i].stopSeconds, large[i].stopSeconds);
    }
}

TEST(StreamingDetector, ReportsCallsWithinOneFrameOfTheirEnd) {
    const std::vector<float> audio = makeRecording(7.0, kCalls, 0);
    usv::StreamingDetector detector = makeDetector(audio);
    const std::size_t blockSize = kSampleRate / 100;  // 10 ms
    std::vector<usv::DetectedCall> calls;
    std::size_t delaysChecked = 0;
    for (std::size_t first = 0; first + blockSize <= audio.size(); first += blockSize) {
        calls.clear();
        detector.feed(audio.data() + first, blockSize, calls);
        for (const usv::DetectedCall& call : calls) {
            const double streamTime = static_cast<double>(detector.samplesReceived()) / kSampleRate;
            EXPECT_LE(streamTime - call.stopSeconds, 1.0);
            ++delaysChecked;
        }
    }
    EXPECT_GT(delaysChecked, 0u);
}

TEST(StreamingDetector, NoiseOnlyStreamReportsNothing) {
    const std::vector<float> calibrationAudio = makeRecording(7.0, kCalls, 0);
    const std::vector<float> quietAudio = makeRecording(7.0, {}, 1);
    usv::StreamingDetector detector = makeDetector(calibrationAudio);
    EXPECT_TRUE(stream(detector, quietAudio, 0.01).empty());
}

TEST(StreamingDetector, CallDurationFilterDropsShortCalls) {
    // A 4 ms chirp is a call to the plain detector but under the 8 ms minimum of call_duration.
    std::vector<PlantedCall> calls = kCalls;
    calls.push_back({5.60, 0.004});
    const std::vector<float> audio = makeRecording(7.0, calls, 0);
    usv::DetectorSettings settings = calibratedSettings(audio);
    settings.filterCallDuration = true;  // "twentyfive": true with call_duration [0.008, 0.15]
    settings.minCallSeconds = 0.008;
    settings.maxCallSeconds = 0.15;
    usv::StreamingDetector detector(settings);

    const std::vector<usv::DetectedCall> detected = stream(detector, audio, 0.01);
    ASSERT_EQ(detected.size(), kCalls.size());
    for (const usv::DetectedCall& call : detected) EXPECT_GE(call.stopSeconds - call.startSeconds, 0.008);
}

TEST(StreamingDetector, FinalPartialFrameIsAnalyzedAtFlush) {
    // 1.3 s stream: the call at 1.20 s ends in the guard zone of the only full frame, and the
    // leftover 0.8 s buffer has a length (200000 samples) that differs from the planned frame.
    const std::vector<float> audio = makeRecording(7.0, kCalls, 0);
    usv::StreamingDetector detector = makeDetector(audio);
    std::vector<usv::DetectedCall> calls;
    detector.feed(audio.data(), static_cast<std::size_t>(1.3 * kSampleRate), calls);
    EXPECT_TRUE(calls.empty());
    detector.flush(calls);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_NEAR(calls[0].startSeconds, 1.20, 0.01);
}

TEST(StreamingDetector, RejectsBandAboveNyquist) {
    usv::DetectorSettings settings;
    settings.sampleRate = 50000;  // Nyquist 25 kHz, below the 30 kHz band edge
    EXPECT_THROW(usv::StreamingDetector detector(settings), std::invalid_argument);
}
