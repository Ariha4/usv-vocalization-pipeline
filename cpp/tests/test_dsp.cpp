// DSP building blocks, checked against values printed by scipy 1.18 / numpy 2.5.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "usv/dsp.hpp"

namespace {

// 301 samples of sin(0.3 n) + 0.5 cos(0.002 n^1.5): odd length, not a power of two.
std::vector<double> referenceSignal() {
    std::vector<double> signal(301);
    for (std::size_t n = 0; n < signal.size(); ++n) {
        const double index = static_cast<double>(n);
        signal[n] = std::sin(0.3 * index) + 0.5 * std::cos(0.002 * std::pow(index, 1.5));
    }
    return signal;
}

void expectCoefficientsNear(const std::vector<double>& actual, const std::vector<double>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-12 * (1.0 + std::abs(expected[i]))) << "coefficient " << i;
    }
}

}  // namespace

TEST(Butterworth, BandpassMatchesScipy) {
    // scipy.signal.butter(3, [20000 / 125000, 30000 / 125000], btype='band')
    const usv::FilterCoefficients filter = usv::designButterworthBandpass(3, 20000.0, 30000.0, 250000.0);
    expectCoefficientsNear(filter.b, {0.00156701035058827, 0.0, -0.0047010310517648, 0.0, 0.0047010310517648,
                                      0.0, -0.00156701035058827});
    expectCoefficientsNear(filter.a, {1.0, -4.483823886868297, 9.222934964543017, -10.896321027073993,
                                      7.794921511631508, -3.20273610708697, 0.6041096995072748});
}

TEST(Butterworth, LowpassMatchesScipy) {
    // scipy.signal.butter(3, 500 / 125000, btype='low')
    const usv::FilterCoefficients filter = usv::designButterworthLowpass(3, 500.0, 250000.0);
    expectCoefficientsNear(filter.b, {2.4496227637460386e-07, 7.3488682912381157e-07, 7.3488682912381157e-07,
                                      2.4496227637460386e-07});
    expectCoefficientsNear(filter.a, {1.0, -2.974867424113648, 2.9500496793274675, -0.9751802955156089});
}

TEST(ZeroPhaseFilter, MatchesScipyFiltfilt) {
    // scipy.signal.filtfilt(*butter(3, [0.1, 0.3], btype='band'), x)
    const usv::FilterCoefficients filter = usv::designButterworthBandpass(3, 0.1, 0.3, 2.0);
    const std::vector<double> signal = referenceSignal();
    std::vector<double> output(signal.size());
    std::vector<double> scratch(signal.size() + 2 * usv::filtfiltPadLength(filter));
    usv::zeroPhaseFilter(filter, signal.data(), signal.size(), output.data(), scratch);

    EXPECT_NEAR(output[0], -0.04671596825157406, 1e-10);
    EXPECT_NEAR(output[25], 0.35278154965272657, 1e-10);
    EXPECT_NEAR(output[150], 0.3175764430094434, 1e-10);
    EXPECT_NEAR(output[300], -0.011470071892690536, 1e-10);
}

TEST(ZeroPhaseFilter, RejectsSignalShorterThanPadding) {
    const usv::FilterCoefficients filter = usv::designButterworthLowpass(3, 500.0, 250000.0);
    std::vector<double> signal(12, 1.0);  // pad length is 3 * 4 = 12
    std::vector<double> scratch(100);
    EXPECT_THROW(usv::zeroPhaseFilter(filter, signal.data(), signal.size(), signal.data(), scratch),
                 std::invalid_argument);
}

TEST(HilbertEnvelope, MatchesScipyOnOddLength) {
    // np.abs(scipy.signal.hilbert(x))
    const std::vector<double> signal = referenceSignal();
    std::vector<double> envelope(signal.size());
    usv::HilbertEnvelope hilbert(signal.size());
    hilbert.compute(signal.data(), signal.size(), envelope.data());

    EXPECT_NEAR(envelope[0], 1.1607321137348356, 1e-10);
    EXPECT_NEAR(envelope[77], 1.199193036538226, 1e-10);
    EXPECT_NEAR(envelope[150], 0.9071101110246108, 1e-10);
    EXPECT_NEAR(envelope[300], 1.0770111630383157, 1e-10);
}

TEST(Fft, MatchesDirectDftForSmoothAndPrimeLengths) {
    // 60 = 4 * 3 * 5 takes the mixed-radix path; 97 is prime and goes through Bluestein.
    for (std::size_t length : {std::size_t{60}, std::size_t{97}}) {
        std::vector<std::complex<double>> data(length);
        for (std::size_t n = 0; n < length; ++n) data[n] = {std::sin(0.37 * n) + 0.1 * n, std::cos(1.3 * n)};
        const std::vector<std::complex<double>> original = data;

        usv::Fft fft;
        fft.transform(data, length, false);
        for (std::size_t k = 0; k < length; ++k) {
            std::complex<double> expected(0.0, 0.0);  // sum_n x[n] exp(-2 pi i k n / N)
            for (std::size_t n = 0; n < length; ++n) {
                expected += original[n] * std::polar(1.0, -2.0 * 3.14159265358979323846 * double(k * n % length) / length);
            }
            EXPECT_NEAR(std::abs(data[k] - expected), 0.0, 1e-9) << "length " << length << " bin " << k;
        }
        fft.transform(data, length, true);  // and back again
        for (std::size_t n = 0; n < length; ++n) EXPECT_NEAR(std::abs(data[n] - original[n]), 0.0, 1e-12);
    }
}

TEST(HilbertEnvelope, ToneHasFlatEnvelopeAtItsAmplitude) {
    const std::size_t length = 1000;  // whole number of periods, so no edge effects
    std::vector<double> tone(length);
    for (std::size_t n = 0; n < length; ++n) tone[n] = 0.7 * std::cos(2.0 * 3.14159265358979323846 * 50.0 * n / length);
    std::vector<double> envelope(length);
    usv::HilbertEnvelope hilbert(length);
    hilbert.compute(tone.data(), length, envelope.data());
    for (double value : envelope) EXPECT_NEAR(value, 0.7, 1e-9);
}

TEST(EnvelopeExtractor, EnvelopeRisesOnlyDuringAToneBurst) {
    const int sampleRate = 250000;
    std::vector<float> audio(sampleRate / 2, 0.0f);  // 0.5 s of silence with a 25 kHz burst at 200-250 ms
    for (int n = 50000; n < 62500; ++n) {
        audio[static_cast<std::size_t>(n)] = 0.3f * static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * 25000.0 * n / sampleRate));
    }
    usv::EnvelopeExtractor extractor(sampleRate, 20000.0, 30000.0, audio.size());
    extractor.process(audio.data(), audio.size());

    const std::vector<double>& envelope = extractor.downsampledEnvelope();
    ASSERT_EQ(envelope.size(), 500u);  // one value per millisecond
    ASSERT_EQ(extractor.envelopeDerivative().size(), 500u);
    EXPECT_GT(envelope[225], 0.3 * 32768 * 0.9);  // int16 scale, near full amplitude mid-burst
    EXPECT_LT(envelope[100], 1.0);
    EXPECT_LT(envelope[400], 1.0);
}

TEST(EnvelopeExtractor, RejectsSampleRateThatIsNotAMultipleOf1000) {
    EXPECT_THROW(usv::EnvelopeExtractor(44100, 20000.0, 21000.0, 44100), std::invalid_argument);
}
