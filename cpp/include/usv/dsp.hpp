// Signal-processing building blocks for the USV detector.
//
// These mirror the scipy/numpy calls in usv_pipeline/usv_library.py::get_env:
//   butter(3, band, 'band') + filtfilt  ->  designButterworthBandpass + zeroPhaseFilter
//   hilbert + abs                       ->  HilbertEnvelope::compute
//   butter(3, 500 Hz, 'low') + filtfilt ->  designButterworthLowpass + zeroPhaseFilter
//   [::fs/1000] + np.gradient           ->  EnvelopeExtractor::process
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace usv {

// Coefficients of an IIR filter: y[n] = (sum b[k] x[n-k] - sum_{k>=1} a[k] y[n-k]) / a[0].
struct FilterCoefficients {
    std::vector<double> b;  // numerator (feed-forward)
    std::vector<double> a;  // denominator (feedback), a[0] == 1
};

FilterCoefficients designButterworthBandpass(int order, double lowHz, double highHz, double sampleRate);
FilterCoefficients designButterworthLowpass(int order, double cutoffHz, double sampleRate);

// Number of samples scipy.signal.filtfilt mirrors onto each end of the signal by default.
std::size_t filtfiltPadLength(const FilterCoefficients& filter);

// Forward-backward filtering, matching scipy.signal.filtfilt(b, a, x) with its defaults
// (odd extension, steady-state initial conditions). `scratch` must hold at least
// length + 2 * filtfiltPadLength(filter) values; it is reused so nothing is allocated here.
// `input` and `output` may be the same buffer.
void zeroPhaseFilter(const FilterCoefficients& filter, const double* input, std::size_t length,
                     double* output, std::vector<double>& scratch);

// Cooley-Tukey FFT for lengths whose prime factors are all small (2, 3, 5, 7, 11, 13).
// The 1 s frame at 250 kHz is 250000 = 4 * 4 * 5^6 samples, so it is handled directly.
class MixedRadixFft {
public:
    static bool canHandle(std::size_t length);
    void prepare(std::size_t length);  // factors + root table; does nothing if already prepared
    void transform(std::complex<double>* data, bool inverse);  // in place, unscaled

private:
    std::size_t length_ = 0;
    std::vector<std::size_t> factors_;
    std::vector<std::complex<double>> roots_;  // exp(-2*pi*i*k/length), k = 0..length-1
    std::vector<std::complex<double>> work_;   // second buffer for the ping-pong passes
};

// DFT of any length. Lengths with a large prime factor (possible for the final frame at
// flush time) go through Bluestein's algorithm, which turns them into a convolution that
// MixedRadixFft can do at a power-of-two size. Inverse transforms are scaled by 1/length.
class Fft {
public:
    void transform(std::vector<std::complex<double>>& data, std::size_t length, bool inverse);

private:
    void bluestein(std::vector<std::complex<double>>& data, std::size_t length, bool inverse);

    MixedRadixFft plan_;
    std::size_t chirpLength_ = 0;
    std::vector<std::complex<double>> chirp_;          // exp(-pi*i*n^2/N)
    std::vector<std::complex<double>> chirpSpectrum_;  // FFT of the conjugate chirp
    std::vector<std::complex<double>> convolution_;
};

// Amplitude envelope |analytic signal| via the FFT, matching np.abs(scipy.signal.hilbert(x)).
class HilbertEnvelope {
public:
    explicit HilbertEnvelope(std::size_t frameLength);  // plans the FFT for this length up front
    void compute(const double* input, std::size_t length, double* envelope);

private:
    Fft fft_;
    std::vector<std::complex<double>> spectrum_;
};

// Runs the full get_env chain on one frame and keeps the 1 kHz envelope and its derivative.
class EnvelopeExtractor {
public:
    EnvelopeExtractor(int sampleRate, double lowHz, double highHz, std::size_t maxFrameLength);

    // Processes `length` float samples in [-1, 1]. Results are in downsampledEnvelope() and
    // envelopeDerivative(), valid until the next call.
    void process(const float* samples, std::size_t length);

    const std::vector<double>& downsampledEnvelope() const { return downsampled_; }
    const std::vector<double>& envelopeDerivative() const { return derivative_; }

private:
    std::size_t downsampleFactor_;
    FilterCoefficients bandpass_;
    FilterCoefficients lowpass_;
    HilbertEnvelope hilbert_;
    std::vector<double> signal_;      // int16-scaled input, then band-filtered signal
    std::vector<double> envelope_;    // Hilbert envelope, then its smoothed version
    std::vector<double> scratch_;     // padded workspace for zeroPhaseFilter
    std::vector<double> downsampled_; // resize() within reserved capacity never reallocates
    std::vector<double> derivative_;
};

}  // namespace usv
