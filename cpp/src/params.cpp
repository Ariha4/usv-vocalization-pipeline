#include "usv/params.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

namespace usv {
namespace {

using Json = nlohmann::json;

std::string joinProblems(const std::vector<std::string>& problems, const std::string& source) {
    std::string message = "Invalid detection parameters";
    if (!source.empty()) message += " in " + source;
    message += ":";
    for (const std::string& problem : problems) message += "\n  - " + problem;
    return message;
}

// JSON booleans are not numbers here: `"window_size": true` is a mistake, not the number 1.
bool isNumber(const Json& value) { return value.is_number() && std::isfinite(value.get<double>()); }

// Reads a [low, high] pair with minimumLow <= low < high. Returns false and records a problem otherwise.
bool readPair(const Json& params, const std::string& key, double minimumLow, double& low, double& high,
              std::vector<std::string>& problems) {
    const Json& value = params.at(key);
    if (!value.is_array() || value.size() != 2 || !isNumber(value[0]) || !isNumber(value[1])) {
        problems.push_back(key + " must be a list of two numbers [low, high], got " + value.dump());
        return false;
    }
    low = value[0].get<double>();
    high = value[1].get<double>();
    if (low < minimumLow || low >= high) {
        problems.push_back(key + " must satisfy low < high with low >= 0, got " + value.dump());
        return false;
    }
    return true;
}

// Reads a number that must be present and >= 0 (the std multipliers).
void readMultiplier(const Json& params, const std::string& key, double& out, std::vector<std::string>& problems) {
    if (!params.contains(key)) return;  // a missing key is reported with the other required keys
    if (!isNumber(params[key]) || params[key].get<double>() < 0.0) {
        problems.push_back(key + " must be a number >= 0, got " + params[key].dump());
        return;
    }
    out = params[key].get<double>();
}

}  // namespace

ParamsError::ParamsError(const std::vector<std::string>& problems, const std::string& source)
    : std::runtime_error(joinProblems(problems, source)), problems_(problems) {}

DetectionParams parseParams(const std::string& jsonText, int sampleRate, const std::string& source) {
    // Parse without exceptions (the third argument), so bad JSON becomes a ParamsError like everything else.
    const Json params = Json::parse(jsonText, nullptr, false);
    if (params.is_discarded()) throw ParamsError({"not valid JSON"}, source);
    if (!params.is_object()) throw ParamsError({"expected a JSON object, got " + params.dump()}, source);

    DetectionParams result;
    std::vector<std::string> problems;
    result.hasExportedThresholds =
        params.contains("onset_params") || params.contains("offset_params") || params.contains("amp_thresh");

    // Without exported thresholds, the multipliers are needed to calibrate them.
    std::vector<std::string> required = {"freq_range", "window_size"};
    if (!result.hasExportedThresholds) {
        required.push_back("on_std_multiplier");
        required.push_back("off_std_multiplier");
        required.push_back("amp_std_multiplier");
    }
    for (const std::string& key : required) {
        if (!params.contains(key)) problems.push_back("missing required key '" + key + "'");
    }

    if (params.contains("freq_range") &&
        readPair(params, "freq_range", 0.0, result.freqLowHz, result.freqHighHz, problems)) {
        if (result.freqLowHz == 0.0) problems.push_back("freq_range low edge must be above 0 Hz for a bandpass filter");
        if (sampleRate > 0 && result.freqHighHz >= sampleRate / 2.0) {
            problems.push_back("freq_range upper edge " + params["freq_range"][1].dump() +
                               " Hz must be below the Nyquist frequency (" + std::to_string(sampleRate / 2) +
                               " Hz) for a " + std::to_string(sampleRate) + " Hz recording");
        }
    }

    // is_number_integer() is false for 30.0, which the Python check also rejects.
    if (params.contains("window_size")) {
        const Json& window = params["window_size"];
        if (!window.is_number_integer() || window.get<long long>() < 1) {
            problems.push_back("window_size must be a positive whole number of milliseconds, got " + window.dump());
        } else {
            result.windowSizeMs = static_cast<int>(window.get<long long>());
        }
    }

    readMultiplier(params, "on_std_multiplier", result.onStdMultiplier, problems);
    readMultiplier(params, "off_std_multiplier", result.offStdMultiplier, problems);
    readMultiplier(params, "amp_std_multiplier", result.ampStdMultiplier, problems);

    if (result.hasExportedThresholds) {
        const Json onset = params.value("onset_params", Json());
        const Json offset = params.value("offset_params", Json());
        const Json amp = params.value("amp_thresh", Json());
        if (onset.is_object() && onset.contains("on_thresh") && isNumber(onset["on_thresh"])) {
            result.onThreshold = onset["on_thresh"].get<double>();
        } else {
            problems.push_back("onset_params.on_thresh must be a number (exported thresholds are incomplete)");
        }
        if (offset.is_object() && offset.contains("off_thresh") && isNumber(offset["off_thresh"])) {
            result.offThreshold = offset["off_thresh"].get<double>();
        } else {
            problems.push_back("offset_params.off_thresh must be a number (exported thresholds are incomplete)");
        }
        if (isNumber(amp)) {
            result.ampThreshold = amp.get<double>();
        } else {
            problems.push_back("amp_thresh must be a number (exported thresholds are incomplete)");
        }
    }

    const Json twentyfive = params.value("twentyfive", Json(false));
    if (!twentyfive.is_boolean()) {
        problems.push_back("twentyfive must be true or false, got " + twentyfive.dump());
    } else if (twentyfive.get<bool>()) {
        result.twentyfive = true;
        if (!params.contains("call_duration")) {
            problems.push_back("missing required key 'call_duration' (needed when twentyfive is true)");
        } else {
            readPair(params, "call_duration", 0.0, result.minCallSeconds, result.maxCallSeconds, problems);
        }
    }

    if (!problems.empty()) throw ParamsError(problems, source);
    return result;
}

DetectionParams loadParams(const std::string& path, int sampleRate) {
    std::ifstream file(path);
    if (!file) throw ParamsError({"could not open the file"}, path);
    std::stringstream contents;
    contents << file.rdbuf();
    return parseParams(contents.str(), sampleRate, path);
}

DetectorSettings toDetectorSettings(const DetectionParams& params, int sampleRate) {
    DetectorSettings settings;
    settings.sampleRate = sampleRate;
    settings.freqLowHz = params.freqLowHz;
    settings.freqHighHz = params.freqHighHz;
    settings.windowSizeMs = params.windowSizeMs;
    settings.onThreshold = params.onThreshold;
    settings.offThreshold = params.offThreshold;
    settings.ampThreshold = params.ampThreshold;
    settings.filterCallDuration = params.twentyfive;
    settings.minCallSeconds = params.minCallSeconds;
    settings.maxCallSeconds = params.maxCallSeconds;
    return settings;
}

}  // namespace usv
