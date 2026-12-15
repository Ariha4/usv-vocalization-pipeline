// Command-line streaming detector: the C++ counterpart of `python -m usv_pipeline.live`.
//
//   usv_detect recording.f32 --fs 250000 --params default_params/25kHz_with_trial_starts.json
//
// The input is raw mono audio: 32-bit floats in [-1, 1], in the machine's byte order (little-endian
// on x86 and ARM Linux), which is what numpy's `audio.astype(np.float32).tofile(path)` writes.
// To convert a WAV file (first channel), with the Python dependencies installed:
//   python -c "import soundfile as sf; sf.read('in.wav', dtype='float32', always_2d=True)[0][:, 0].tofile('out.f32')"
//
// Prints one detected call per line as "start,stop" (seconds) on stdout; messages go to stderr.
// --timings FILE writes how long each feed() call took, one value per line in nanoseconds,
// for `python -m scripts.benchmark_detectors`.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "usv/detector.hpp"
#include "usv/params.hpp"

namespace {

void printUsage() {
    std::fprintf(stderr,
                 "usage: usv_detect AUDIO.f32 --fs HZ --params JSON [--block-ms 10] "
                 "[--calibration-seconds 5] [--timings FILE]\n");
}

void printCalls(const std::vector<usv::DetectedCall>& calls, std::size_t firstNew) {
    for (std::size_t i = firstNew; i < calls.size(); ++i) {
        std::printf("%.3f,%.3f\n", calls[i].startSeconds, calls[i].stopSeconds);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string audioPath, paramsPath, timingsPath;
    int sampleRate = 0;
    double blockMs = 10.0;
    double calibrationSeconds = 5.0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--params" && hasValue) {
            paramsPath = argv[++i];
        } else if (arg == "--fs" && hasValue) {
            sampleRate = std::atoi(argv[++i]);
        } else if (arg == "--block-ms" && hasValue) {
            blockMs = std::atof(argv[++i]);
        } else if (arg == "--calibration-seconds" && hasValue) {
            calibrationSeconds = std::atof(argv[++i]);
        } else if (arg == "--timings" && hasValue) {
            timingsPath = argv[++i];
        } else if (!arg.empty() && arg[0] != '-' && audioPath.empty()) {
            audioPath = arg;
        } else {
            printUsage();
            return 2;
        }
    }
    if (audioPath.empty() || paramsPath.empty() || sampleRate <= 0 || blockMs <= 0.0) {
        printUsage();
        return 2;
    }

    try {
        // std::ifstream closes the file in its destructor (RAII), however this block is left.
        std::ifstream audio(audioPath, std::ios::binary);
        if (!audio) throw std::runtime_error("could not open " + audioPath);
        const usv::DetectionParams params = usv::loadParams(paramsPath, sampleRate);
        usv::DetectorSettings settings = usv::toDetectorSettings(params, sampleRate);

        // Same block size as iter_wav_blocks: int(fs * block_duration), at least one sample.
        std::size_t blockSize = static_cast<std::size_t>(sampleRate * blockMs / 1000.0);
        if (blockSize == 0) blockSize = 1;
        std::vector<float> block(blockSize);

        // Calibration audio, kept until there is enough of it (only without exported thresholds).
        std::vector<float> calibration;
        const std::size_t calibrationTarget = static_cast<std::size_t>(calibrationSeconds * sampleRate);

        // Allocate everything the loop below writes to before it starts.
        std::vector<usv::DetectedCall> calls;
        calls.reserve(4096);
        std::vector<std::int64_t> feedNanoseconds;
        if (!timingsPath.empty()) {
            const std::uintmax_t totalSamples = std::filesystem::file_size(audioPath) / sizeof(float);
            feedNanoseconds.reserve(static_cast<std::size_t>(totalSamples / blockSize + 1));
        }

        // std::optional holds either nothing or one detector object, stored inside the optional
        // itself rather than behind a pointer. It stays empty until the thresholds are known.
        std::optional<usv::StreamingDetector> detector;
        if (params.hasExportedThresholds) {
            detector.emplace(settings);
            std::fprintf(stderr, "Using thresholds from the parameter file.\n");
        } else {
            calibration.reserve(calibrationTarget + blockSize);
        }

        while (true) {
            // Read up to one block of raw floats straight into the reused block buffer.
            audio.read(reinterpret_cast<char*>(block.data()), static_cast<std::streamsize>(blockSize * sizeof(float)));
            const std::size_t count = static_cast<std::size_t>(audio.gcount()) / sizeof(float);
            if (count == 0) break;

            if (!detector.has_value()) {
                // Same rule as run_live: collect whole blocks until the window is full, then
                // calibrate, and run the calibration audio itself through the detector too.
                calibration.insert(calibration.end(), block.begin(), block.begin() + static_cast<std::ptrdiff_t>(count));
                if (calibration.size() >= calibrationTarget) {
                    const usv::Thresholds thresholds = usv::calibrateThresholds(
                        calibration.data(), calibration.size(), sampleRate, params.freqLowHz, params.freqHighHz,
                        params.onStdMultiplier, params.offStdMultiplier, params.ampStdMultiplier);
                    settings.onThreshold = thresholds.on;
                    settings.offThreshold = thresholds.off;
                    settings.ampThreshold = thresholds.amp;
                    detector.emplace(settings);
                    std::fprintf(stderr, "Calibrated on %.1f s of audio.\n",
                                 static_cast<double>(calibration.size()) / sampleRate);
                    const std::size_t before = calls.size();
                    detector->feed(calibration.data(), calibration.size(), calls);
                    printCalls(calls, before);
                }
                continue;
            }

            const std::size_t before = calls.size();
            const auto started = std::chrono::steady_clock::now();
            detector->feed(block.data(), count, calls);
            const auto finished = std::chrono::steady_clock::now();
            if (!timingsPath.empty()) {
                feedNanoseconds.push_back(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count());
            }
            printCalls(calls, before);
        }

        if (!detector.has_value()) {
            std::fprintf(stderr, "Stream ended before the %g s calibration window filled. Nothing was analyzed.\n",
                         calibrationSeconds);
        } else {
            const std::size_t before = calls.size();
            detector->flush(calls);
            printCalls(calls, before);
        }
        std::fprintf(stderr, "%zu calls detected.\n", calls.size());

        if (!timingsPath.empty()) {
            std::ofstream timings(timingsPath);
            if (!timings) throw std::runtime_error("could not write " + timingsPath);
            for (std::int64_t nanoseconds : feedNanoseconds) timings << nanoseconds << '\n';
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
