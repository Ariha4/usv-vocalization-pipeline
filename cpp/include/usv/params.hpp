// Reading the detection parameter JSON files in default_params/ (and the files that
// usv_class.export_params writes), with the same checks as usv_pipeline/params.py.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "usv/detector.hpp"

namespace usv {

// Thrown when a parameter file is missing keys or has values the detector can't use.
// what() lists every problem, one per line, like params.ParamsError.
class ParamsError : public std::runtime_error {
public:
    ParamsError(const std::vector<std::string>& problems, const std::string& source);
    const std::vector<std::string>& problems() const { return problems_; }

private:
    std::vector<std::string> problems_;
};

struct DetectionParams {
    double freqLowHz = 0.0;
    double freqHighHz = 0.0;
    int windowSizeMs = 0;

    // Used to calibrate thresholds when the file has no exported ones.
    double onStdMultiplier = 0.0;
    double offStdMultiplier = 0.0;
    double ampStdMultiplier = 0.0;

    // Thresholds exported by an offline run. When present, no calibration is needed.
    bool hasExportedThresholds = false;
    double onThreshold = 0.0;
    double offThreshold = 0.0;
    double ampThreshold = 0.0;

    bool twentyfive = false;  // when true, keep only calls whose length is in call_duration
    double minCallSeconds = 0.0;
    double maxCallSeconds = 0.0;
};

// Parses and validates JSON text. sampleRate <= 0 skips the Nyquist check on freq_range.
DetectionParams parseParams(const std::string& jsonText, int sampleRate, const std::string& source = "");

// Reads a file and calls parseParams. Unreadable files and invalid JSON throw ParamsError too.
DetectionParams loadParams(const std::string& path, int sampleRate);

// Detector settings for these parameters. Thresholds are the exported ones, or zero when the
// file has none (set them from calibrateThresholds before building the detector).
DetectorSettings toDetectorSettings(const DetectionParams& params, int sampleRate);

}  // namespace usv
