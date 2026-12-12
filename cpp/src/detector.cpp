#include "usv/detector.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace usv {
namespace {

double roundToMillisecond(double seconds) { return std::round(seconds * 1000.0) / 1000.0; }

double maxInRange(const std::vector<double>& values, std::size_t begin, std::size_t end) {
    double largest = -std::numeric_limits<double>::infinity();
    for (std::size_t i = begin; i < end; ++i) {
        if (values[i] > largest) largest = values[i];
    }
    return largest;
}

}  // namespace

// An onset is a sample where the envelope rises faster than onThreshold after at least
// windowSizeMs quiet samples (samples before the frame start count as quiet).
void findOnsets(const std::vector<double>& envelopeDerivative, int windowSizeMs, double onThreshold,
                std::vector<std::uint8_t>& isOnset) {
    const std::size_t count = envelopeDerivative.size();
    const std::size_t window = static_cast<std::size_t>(windowSizeMs);
    isOnset.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        bool quietBefore = true;
        const std::size_t windowStart = (i >= window) ? i - window : 0;
        for (std::size_t j = windowStart; j < i; ++j) {
            if (envelopeDerivative[j] > onThreshold) quietBefore = false;
        }
        isOnset[i] = (envelopeDerivative[i] > onThreshold && quietBefore) ? 1 : 0;
    }
}

// An offset is the last sample above offThreshold before a quiet stretch. Like get_offsets,
// the stretch checked is the next windowSizeMs - 1 samples; past the frame end counts as quiet.
void findOffsets(const std::vector<double>& envelope, int windowSizeMs, double offThreshold,
                 std::vector<std::uint8_t>& isOffset) {
    const std::size_t count = envelope.size();
    const std::size_t window = static_cast<std::size_t>(windowSizeMs);
    isOffset.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        bool quietAfter = true;
        for (std::size_t j = i + 1; j < i + window && j < count; ++j) {
            if (envelope[j] > offThreshold) quietAfter = false;
        }
        isOffset[i] = (envelope[i] > offThreshold && quietAfter) ? 1 : 0;
    }
}

// Pairs each onset with the next offset (verify_usv), then drops candidates whose envelope
// never reaches ampThreshold. When two onsets share an offset, only one pair survives.
void pairCalls(const std::vector<double>& envelope, const std::vector<std::uint8_t>& isOnset,
               const std::vector<std::uint8_t>& isOffset, double ampThreshold, std::vector<IndexPair>& pairs) {
    pairs.clear();
    std::size_t firstUnpaired = 0;  // pairs[firstUnpaired..] are onsets still waiting for an offset
    for (std::size_t i = 0; i < envelope.size(); ++i) {
        // A sample that is both an onset and an offset cancels out (onsets - offsets == 0).
        if (isOnset[i] && !isOffset[i]) {
            pairs.push_back({i, 0});
        } else if (isOffset[i] && !isOnset[i]) {
            for (std::size_t k = firstUnpaired; k < pairs.size(); ++k) pairs[k].stop = i;
            firstUnpaired = pairs.size();
        }
    }
    pairs.resize(firstUnpaired);  // onsets with no offset after them are not calls

    std::size_t i = 0;
    while (i < pairs.size()) {
        if (i + 1 < pairs.size() && pairs[i].stop == pairs[i + 1].stop) {
            // Two onsets, one offset: if the envelope between the onsets stays low, the first
            // onset was noise; otherwise keep the first (longer) pair.
            const double peak = maxInRange(envelope, pairs[i].start, pairs[i + 1].start);
            pairs.erase(pairs.begin() + static_cast<std::ptrdiff_t>(peak < ampThreshold ? i : i + 1));
            continue;
        }
        if (maxInRange(envelope, pairs[i].start, pairs[i].stop) < ampThreshold) {
            pairs.erase(pairs.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        ++i;
    }
}

Thresholds calibrateThresholds(const float* samples, std::size_t count, int sampleRate, double freqLowHz,
                               double freqHighHz, double onStdMultiplier, double offStdMultiplier,
                               double ampStdMultiplier) {
    EnvelopeExtractor extractor(sampleRate, freqLowHz, freqHighHz, count);
    extractor.process(samples, count);

    // Mean and population standard deviation (np.std) of a series.
    auto meanAndStd = [](const std::vector<double>& values, double& mean, double& std) {
        double sum = 0.0;
        for (double value : values) sum += value;
        mean = sum / static_cast<double>(values.size());
        double squaredDeviations = 0.0;
        for (double value : values) squaredDeviations += (value - mean) * (value - mean);
        std = std::sqrt(squaredDeviations / static_cast<double>(values.size()));
    };
    double slopeMean = 0.0, slopeStd = 0.0, levelMean = 0.0, levelStd = 0.0;
    meanAndStd(extractor.envelopeDerivative(), slopeMean, slopeStd);
    meanAndStd(extractor.downsampledEnvelope(), levelMean, levelStd);

    return {slopeMean + slopeStd * onStdMultiplier, levelMean + levelStd * offStdMultiplier,
            levelMean + levelStd * ampStdMultiplier};
}

StreamingDetector::StreamingDetector(const DetectorSettings& settings)
    : settings_(settings),
      frameLength_(static_cast<std::size_t>(settings.sampleRate * settings.frameDurationSeconds)),
      hopLength_(frameLength_ / 2),
      extractor_(settings.sampleRate, settings.freqLowHz, settings.freqHighHz, frameLength_),
      buffer_(frameLength_) {
    if (settings.guardDurationSeconds >= settings.frameDurationSeconds / 2) {
        throw std::invalid_argument("guard duration must be shorter than half a frame");
    }
    if (settings.freqLowHz <= 0.0 || settings.freqHighHz <= settings.freqLowHz ||
        settings.freqHighHz >= settings.sampleRate / 2.0) {
        throw std::invalid_argument("frequency band must satisfy 0 < low < high < sampleRate / 2");
    }
    // Size every per-frame buffer up front: frames then run without touching the heap.
    const std::size_t envelopeLength = frameLength_ / static_cast<std::size_t>(settings.sampleRate / 1000) + 1;
    isOnset_.reserve(envelopeLength);
    isOffset_.reserve(envelopeLength);
    pairs_.reserve(envelopeLength);
    recentCalls_.reserve(envelopeLength);
}

void StreamingDetector::feed(const float* samples, std::size_t count, std::vector<DetectedCall>& newCalls) {
    samplesReceived_ += static_cast<std::int64_t>(count);
    std::size_t consumed = 0;
    while (consumed < count) {
        // Copy as much of the block as fits into the frame buffer.
        std::size_t toCopy = frameLength_ - bufferedCount_;
        if (toCopy > count - consumed) toCopy = count - consumed;
        for (std::size_t i = 0; i < toCopy; ++i) buffer_[bufferedCount_ + i] = samples[consumed + i];
        bufferedCount_ += toCopy;
        consumed += toCopy;
        if (bufferedCount_ < frameLength_) break;

        // A full frame: analyze it, then slide the second half to the front (the 50% hop).
        const double frameEndSeconds =
            static_cast<double>(bufferStartSample_ + static_cast<std::int64_t>(frameLength_)) / settings_.sampleRate;
        processFrame(frameLength_, frameEndSeconds - settings_.guardDurationSeconds, newCalls);
        for (std::size_t i = hopLength_; i < frameLength_; ++i) buffer_[i - hopLength_] = buffer_[i];
        bufferedCount_ = frameLength_ - hopLength_;
        bufferStartSample_ += static_cast<std::int64_t>(hopLength_);
    }
}

void StreamingDetector::flush(std::vector<DetectedCall>& newCalls) {
    if (bufferedCount_ < static_cast<std::size_t>(settings_.sampleRate / 10)) return;  // under 100 ms
    processFrame(bufferedCount_, std::numeric_limits<double>::infinity(), newCalls);
    bufferedCount_ = 0;
}

void StreamingDetector::processFrame(std::size_t frameLength, double reportBeforeSeconds,
                                     std::vector<DetectedCall>& newCalls) {
    extractor_.process(buffer_.data(), frameLength);
    const std::vector<double>& envelope = extractor_.downsampledEnvelope();
    findOnsets(extractor_.envelopeDerivative(), settings_.windowSizeMs, settings_.onThreshold, isOnset_);
    findOffsets(envelope, settings_.windowSizeMs, settings_.offThreshold, isOffset_);
    pairCalls(envelope, isOnset_, isOffset_, settings_.ampThreshold, pairs_);

    const double frameStart = static_cast<double>(bufferStartSample_) / settings_.sampleRate;
    // The previous frame already covered the first window of this one, and onsets right at a
    // frame boundary can be artifacts, so skip them (except in the very first frame).
    const double skipBefore = bufferStartSample_ > 0 ? frameStart + settings_.windowSizeMs / 1000.0 : -1.0;

    // Calls that end over a second before this frame can no longer overlap anything new.
    std::size_t stale = 0;
    while (stale < recentCalls_.size() && recentCalls_[stale].stopSeconds < frameStart - 1.0) ++stale;
    recentCalls_.erase(recentCalls_.begin(), recentCalls_.begin() + static_cast<std::ptrdiff_t>(stale));

    for (const IndexPair& pair : pairs_) {
        const double start = pair.start / 1000.0 + frameStart;
        const double stop = pair.stop / 1000.0 + frameStart;
        if (start < skipBefore) continue;            // covered by the previous frame
        if (stop >= reportBeforeSeconds) continue;   // too close to the edge; next frame sees it whole
        if (settings_.filterCallDuration) {
            const double length = stop - start;
            if (length <= settings_.minCallSeconds || length > settings_.maxCallSeconds) continue;
        }
        if (overlapsReported(start, stop)) continue;  // never report the same call twice
        const DetectedCall call{roundToMillisecond(start), roundToMillisecond(stop)};
        recentCalls_.push_back(call);
        newCalls.push_back(call);
    }
}

bool StreamingDetector::overlapsReported(double start, double stop) const {
    for (const DetectedCall& reported : recentCalls_) {
        if (start <= reported.stopSeconds && stop >= reported.startSeconds) return true;
    }
    return false;
}

}  // namespace usv
