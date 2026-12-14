// Parameter files: the shipped default, exported thresholds, and the mistakes params.py catches.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "usv/params.hpp"

namespace {

const char* kCalibrationParams = R"({
    "freq_range": [20000, 30000], "window_size": 30,
    "on_std_multiplier": 1, "off_std_multiplier": 0.5, "amp_std_multiplier": 1.5,
    "twentyfive": true, "call_duration": [0.008, 0.15]})";

// Collects the problem list, so a test can check that every mistake was reported at once.
std::vector<std::string> problemsFor(const std::string& json, int sampleRate = 250000) {
    try {
        usv::parseParams(json, sampleRate);
    } catch (const usv::ParamsError& error) {
        return error.problems();
    }
    return {};
}

bool mentions(const std::vector<std::string>& problems, const std::string& text) {
    for (const std::string& problem : problems) {
        if (problem.find(text) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

TEST(Params, ReadsTheShippedDefaultFile) {
    const usv::DetectionParams params =
        usv::loadParams(std::string(USV_SOURCE_DIR) + "/../default_params/25kHz_with_trial_starts.json", 250000);
    EXPECT_DOUBLE_EQ(params.freqLowHz, 20000.0);
    EXPECT_DOUBLE_EQ(params.freqHighHz, 30000.0);
    EXPECT_EQ(params.windowSizeMs, 30);
    EXPECT_DOUBLE_EQ(params.offStdMultiplier, 0.5);
    EXPECT_FALSE(params.hasExportedThresholds);
    EXPECT_TRUE(params.twentyfive);
    EXPECT_DOUBLE_EQ(params.minCallSeconds, 0.008);
    EXPECT_DOUBLE_EQ(params.maxCallSeconds, 0.15);
}

TEST(Params, ExportedThresholdsMakeMultipliersOptional) {
    const usv::DetectionParams params = usv::parseParams(R"({
        "freq_range": [20000, 30000], "window_size": 30,
        "onset_params": {"on_thresh": 1.5}, "offset_params": {"off_thresh": 40.0}, "amp_thresh": 90})",
                                                         250000);
    EXPECT_TRUE(params.hasExportedThresholds);
    const usv::DetectorSettings settings = usv::toDetectorSettings(params, 250000);
    EXPECT_DOUBLE_EQ(settings.onThreshold, 1.5);
    EXPECT_DOUBLE_EQ(settings.offThreshold, 40.0);
    EXPECT_DOUBLE_EQ(settings.ampThreshold, 90.0);
    EXPECT_FALSE(settings.filterCallDuration);
}

TEST(Params, ReportsEveryProblemAtOnce) {
    const auto problems = problemsFor(R"({"freq_range": [30000, 20000], "window_size": 30.0,
        "on_std_multiplier": -1, "off_std_multiplier": true, "twentyfive": "yes"})");
    EXPECT_TRUE(mentions(problems, "missing required key 'amp_std_multiplier'"));
    EXPECT_TRUE(mentions(problems, "freq_range must satisfy"));
    EXPECT_TRUE(mentions(problems, "window_size must be a positive whole number"));
    EXPECT_TRUE(mentions(problems, "on_std_multiplier must be a number >= 0"));
    EXPECT_TRUE(mentions(problems, "off_std_multiplier must be a number >= 0"));
    EXPECT_TRUE(mentions(problems, "twentyfive must be true or false"));
    EXPECT_EQ(problems.size(), 6u);
}

TEST(Params, BandAboveNyquistIsRejectedForThatSampleRate) {
    EXPECT_TRUE(problemsFor(kCalibrationParams, 250000).empty());
    EXPECT_TRUE(mentions(problemsFor(kCalibrationParams, 48000), "Nyquist"));
}

TEST(Params, IncompleteExportedThresholdsAreReported) {
    const auto problems = problemsFor(R"({"freq_range": [20000, 30000], "window_size": 30, "amp_thresh": 9})");
    EXPECT_TRUE(mentions(problems, "onset_params.on_thresh"));
    EXPECT_TRUE(mentions(problems, "offset_params.off_thresh"));
}

TEST(Params, InvalidJsonAndMissingFilesThrowParamsError) {
    EXPECT_TRUE(mentions(problemsFor("{\"freq_range\": [20000,"), "not valid JSON"));
    EXPECT_THROW(usv::loadParams("/nonexistent/params.json", 250000), usv::ParamsError);
}
