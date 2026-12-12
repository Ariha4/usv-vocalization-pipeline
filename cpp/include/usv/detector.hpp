// Streaming USV detector: a C++ port of usv_pipeline/live.py::StreamingUSVDetector.
//
// Audio arrives in small blocks (typically 10 ms). Samples are copied into a fixed buffer of
// one frame (default 1 s). Each time the buffer is full, the frame is analyzed and the buffer
// slides forward by half a frame, so consecutive frames overlap by 50%.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "usv/dsp.hpp"

namespace usv {

struct DetectedCall {
    double startSeconds;  // stream time, rounded to the millisecond
    double stopSeconds;
};

// A candidate call as indices into the 1 kHz envelope (1 index == 1 ms).
struct IndexPair {
    std::size_t start;
    std::size_t stop;
};

// The three detection steps from usv_library.py, operating on one frame's 1 kHz envelope.
// Output vectors are resized within their reserved capacity, so callers can reuse them.
void findOnsets(const std::vector<double>& envelopeDerivative, int windowSizeMs, double onThreshold,
                std::vector<std::uint8_t>& isOnset);
void findOffsets(const std::vector<double>& envelope, int windowSizeMs, double offThreshold,
                 std::vector<std::uint8_t>& isOffset);
void pairCalls(const std::vector<double>& envelope, const std::vector<std::uint8_t>& isOnset,
               const std::vector<std::uint8_t>& isOffset, double ampThreshold, std::vector<IndexPair>& pairs);

struct DetectorSettings {
    int sampleRate = 250000;
    double freqLowHz = 20000.0;
    double freqHighHz = 30000.0;
    double onThreshold = 0.0;
    double offThreshold = 0.0;
    double ampThreshold = 0.0;
    int windowSizeMs = 30;
    double frameDurationSeconds = 1.0;
    double guardDurationSeconds = 0.2;
    bool filterCallDuration = false;  // the "twentyfive" call_duration filter
    double minCallSeconds = 0.0;
    double maxCallSeconds = 0.0;
};

struct Thresholds {
    double on;
    double off;
    double amp;
};

// Thresholds from a calibration stretch of session audio: mean + multiplier * std of the
// envelope slope (onsets) and level (offsets, amplitude), as in StreamingUSVDetector.from_calibration.
Thresholds calibrateThresholds(const float* samples, std::size_t count, int sampleRate, double freqLowHz,
                               double freqHighHz, double onStdMultiplier, double offStdMultiplier,
                               double ampStdMultiplier);

class StreamingDetector {
public:
    explicit StreamingDetector(const DetectorSettings& settings);

    // Adds a block of samples and appends any calls it finalized to `newCalls`.
    void feed(const float* samples, std::size_t count, std::vector<DetectedCall>& newCalls);
    // Analyzes what is left in the buffer at the end of the stream.
    void flush(std::vector<DetectedCall>& newCalls);

    const DetectorSettings& settings() const { return settings_; }
    std::int64_t samplesReceived() const { return samplesReceived_; }

private:
    void processFrame(std::size_t frameLength, double reportBeforeSeconds, std::vector<DetectedCall>& newCalls);
    bool overlapsReported(double start, double stop) const;

    DetectorSettings settings_;
    std::size_t frameLength_;
    std::size_t hopLength_;
    EnvelopeExtractor extractor_;

    std::vector<float> buffer_;           // exactly one frame, allocated once
    std::size_t bufferedCount_ = 0;       // valid samples at the front of buffer_
    std::int64_t bufferStartSample_ = 0;  // stream position of buffer_[0], in samples
    std::int64_t samplesReceived_ = 0;

    std::vector<std::uint8_t> isOnset_;   // per-frame work buffers, reused every frame
    std::vector<std::uint8_t> isOffset_;
    std::vector<IndexPair> pairs_;
    std::vector<DetectedCall> recentCalls_;  // reported calls that new calls could still overlap
};

}  // namespace usv
