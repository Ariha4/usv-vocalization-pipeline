#include "usv/dsp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace usv {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::size_t kMaxCoefficients = 16;  // fixed-size filter state, no heap needed

using Complex = std::complex<double>;

// (a + bi)(c + di) = (ac - bd) + (ad + bc)i, written out. Unlike std::complex's operator*,
// it skips the C99 Annex G infinity/NaN recovery, which these finite signals never need.
inline Complex multiply(const Complex& x, const Complex& y) {
    return Complex(x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real());
}

// Expands prod(x - root) into polynomial coefficients, highest power first (numpy.poly).
std::vector<Complex> polynomialFromRoots(const std::vector<Complex>& roots) {
    std::vector<Complex> coefficients(1, Complex(1.0, 0.0));
    for (const Complex& root : roots) {
        std::vector<Complex> next(coefficients.size() + 1, Complex(0.0, 0.0));
        for (std::size_t i = 0; i < coefficients.size(); ++i) {
            next[i] += coefficients[i];             // x * c[i]
            next[i + 1] -= root * coefficients[i];  // -root * c[i]
        }
        coefficients = next;
    }
    return coefficients;
}

// Maps an analog filter (zeros, poles, gain) to a digital one with the bilinear transform,
// s = 2 * fs * (z - 1) / (z + 1), using scipy's normalized design rate fs = 2.
FilterCoefficients bilinearTransform(std::vector<Complex> zeros, std::vector<Complex> poles, double gain) {
    const double twiceRate = 4.0;
    Complex gainRatio(gain, 0.0);
    for (Complex& zero : zeros) {
        gainRatio *= (twiceRate - zero);
        zero = (twiceRate + zero) / (twiceRate - zero);
    }
    for (Complex& pole : poles) {
        gainRatio /= (twiceRate - pole);
        pole = (twiceRate + pole) / (twiceRate - pole);
    }
    // Zeros at analog infinity land on z = -1 (the Nyquist frequency).
    while (zeros.size() < poles.size()) {
        zeros.emplace_back(-1.0, 0.0);
    }
    const std::vector<Complex> numerator = polynomialFromRoots(zeros);
    const std::vector<Complex> denominator = polynomialFromRoots(poles);
    FilterCoefficients filter;
    for (const Complex& value : numerator) filter.b.push_back(gainRatio.real() * value.real());
    for (const Complex& value : denominator) filter.a.push_back(value.real());
    return filter;
}

// Poles of the analog Butterworth lowpass prototype (cutoff 1 rad/s), as in scipy.signal.buttap.
std::vector<Complex> butterworthPrototypePoles(int order) {
    std::vector<Complex> poles;
    for (int m = -order + 1; m < order; m += 2) {
        poles.push_back(-std::exp(Complex(0.0, kPi * m / (2.0 * order))));
    }
    return poles;
}

// Pre-warps a cutoff so the bilinear transform puts it exactly at the requested frequency.
double prewarp(double frequencyHz, double sampleRate) {
    const double normalized = frequencyHz / (sampleRate / 2.0);  // 1.0 == Nyquist
    return 4.0 * std::tan(kPi * normalized / 2.0);
}

void checkOrder(int order) {
    if (order < 1 || 2 * order + 1 > static_cast<int>(kMaxCoefficients)) {
        throw std::invalid_argument("filter order out of range");
    }
}

// Runs a filter over data in place (from the last sample to the first when `backwards`), using the
// transposed direct form II structure that scipy.signal.lfilter also uses.
void runFilterInPlace(const FilterCoefficients& filter, double* data, std::size_t length, bool backwards,
                      const std::array<double, kMaxCoefficients>& initialState) {
    const std::size_t stateSize = filter.a.size() - 1;
    std::array<double, kMaxCoefficients> state = initialState;
    for (std::size_t step = 0; step < length; ++step) {
        const std::size_t index = backwards ? length - 1 - step : step;
        const double input = data[index];
        const double output = filter.b[0] * input + state[0];
        // Each delay slot passes its value one place down and adds this sample's contribution.
        for (std::size_t k = 0; k + 1 < stateSize; ++k) {
            state[k] = filter.b[k + 1] * input - filter.a[k + 1] * output + state[k + 1];
        }
        state[stateSize - 1] = filter.b[stateSize] * input - filter.a[stateSize] * output;
        data[index] = output;
    }
}

}  // namespace

FilterCoefficients designButterworthBandpass(int order, double lowHz, double highHz, double sampleRate) {
    checkOrder(order);
    const double low = prewarp(lowHz, sampleRate);
    const double high = prewarp(highHz, sampleRate);
    const double bandwidth = high - low;
    const double center = std::sqrt(low * high);

    // Lowpass -> bandpass: each prototype pole splits into a pair around the center frequency,
    // and `order` zeros appear at s = 0 (scipy.signal.lp2bp_zpk).
    std::vector<Complex> poles;
    std::vector<Complex> lowerPoles;
    for (const Complex& prototypePole : butterworthPrototypePoles(order)) {
        const Complex scaled = prototypePole * (bandwidth / 2.0);
        const Complex offset = std::sqrt(scaled * scaled - center * center);
        poles.push_back(scaled + offset);
        lowerPoles.push_back(scaled - offset);
    }
    poles.insert(poles.end(), lowerPoles.begin(), lowerPoles.end());
    const std::vector<Complex> zeros(static_cast<std::size_t>(order), Complex(0.0, 0.0));
    return bilinearTransform(zeros, poles, std::pow(bandwidth, order));
}

FilterCoefficients designButterworthLowpass(int order, double cutoffHz, double sampleRate) {
    checkOrder(order);
    const double cutoff = prewarp(cutoffHz, sampleRate);
    std::vector<Complex> poles = butterworthPrototypePoles(order);
    for (Complex& pole : poles) pole *= cutoff;  // scipy.signal.lp2lp_zpk
    return bilinearTransform({}, poles, std::pow(cutoff, order));
}

std::size_t filtfiltPadLength(const FilterCoefficients& filter) {
    return 3 * std::max(filter.a.size(), filter.b.size());
}

void zeroPhaseFilter(const FilterCoefficients& filter, const double* input, std::size_t length,
                     double* output, std::vector<double>& scratch) {
    const std::size_t pad = filtfiltPadLength(filter);
    if (length <= pad) throw std::invalid_argument("signal is too short to filter");
    if (scratch.size() < length + 2 * pad) throw std::invalid_argument("scratch buffer is too small");

    // 1. Odd extension: mirror `pad` samples around each end point, so the filter starts and
    //    ends on a smooth continuation of the signal instead of a jump to zero.
    const double first = input[0];
    const double last = input[length - 1];
    for (std::size_t k = 0; k < pad; ++k) {
        scratch[k] = 2.0 * first - input[pad - k];
        scratch[pad + length + k] = 2.0 * last - input[length - 2 - k];
    }
    for (std::size_t i = 0; i < length; ++i) scratch[pad + i] = input[i];
    const std::size_t extendedLength = length + 2 * pad;

    // 2. Steady-state filter memory for a constant input of 1 (scipy.signal.lfilter_zi). With
    //    unit gain g = sum(b) / sum(a), slot i holds sum over j > i of (b[j] - a[j] * g).
    const std::size_t stateSize = filter.a.size() - 1;
    double sumB = 0.0;
    double sumA = 0.0;
    for (double value : filter.b) sumB += value;
    for (double value : filter.a) sumA += value;
    const double steadyGain = sumB / sumA;
    std::array<double, kMaxCoefficients> unitState{};
    for (std::size_t i = 0; i < stateSize; ++i) {
        for (std::size_t j = i + 1; j <= stateSize; ++j) unitState[i] += filter.b[j] - filter.a[j] * steadyGain;
    }

    // 3. Filter forwards, then backwards. Running twice in opposite directions cancels the
    //    phase delay, so envelope peaks stay at the time the call actually happened.
    std::array<double, kMaxCoefficients> startState{};
    for (std::size_t i = 0; i < stateSize; ++i) startState[i] = unitState[i] * scratch[0];
    runFilterInPlace(filter, scratch.data(), extendedLength, false, startState);
    for (std::size_t i = 0; i < stateSize; ++i) startState[i] = unitState[i] * scratch[extendedLength - 1];
    runFilterInPlace(filter, scratch.data(), extendedLength, true, startState);

    // 4. Drop the padding.
    for (std::size_t i = 0; i < length; ++i) output[i] = scratch[pad + i];
}

namespace {
constexpr std::size_t kMaxRadix = 13;
}  // namespace

bool MixedRadixFft::canHandle(std::size_t length) {
    if (length == 0) return false;
    for (std::size_t factor = 2; factor <= kMaxRadix; ++factor) {
        while (length % factor == 0) length /= factor;
    }
    return length == 1;
}

void MixedRadixFft::prepare(std::size_t length) {
    if (length == length_) return;
    if (!canHandle(length)) throw std::invalid_argument("length has a prime factor above 13");
    // Split the length into radices, preferring 4 (cheaper per sample than two radix-2 passes).
    factors_.clear();
    std::size_t remaining = length;
    while (remaining % 4 == 0) {
        factors_.push_back(4);
        remaining /= 4;
    }
    for (std::size_t factor = 2; factor <= kMaxRadix; ++factor) {
        while (remaining % factor == 0) {
            factors_.push_back(factor);
            remaining /= factor;
        }
    }
    roots_.resize(length);
    for (std::size_t k = 0; k < length; ++k) {
        roots_[k] = std::exp(Complex(0.0, -2.0 * kPi * static_cast<double>(k) / static_cast<double>(length)));
    }
    work_.resize(length);
    length_ = length;
}

// Stockham FFT: each pass splits the remaining length n by a radix r, doing n/r small DFTs of
// size r and multiplying by "twiddle" factors. Passes alternate between `data` and `work_`,
// and the output comes out in natural order, so no bit-reversal shuffle is needed.
void MixedRadixFft::transform(Complex* data, bool inverse) {
    auto root = [&](std::size_t index) { return inverse ? std::conj(roots_[index]) : roots_[index]; };
    std::array<Complex, kMaxRadix * kMaxRadix> kernel;  // exp(-2*pi*i*j*k/r) for this pass

    Complex* source = data;
    Complex* target = work_.data();
    std::size_t remaining = length_;  // n: length of the sub-transforms still to be done
    std::size_t stride = 1;           // spacing between their elements
    for (std::size_t radix : factors_) {
        const std::size_t subLength = remaining / radix;
        for (std::size_t j = 0; j < radix; ++j) {
            for (std::size_t k = 0; k < radix; ++k) kernel[j * radix + k] = root((j * k % radix) * (length_ / radix));
        }
        for (std::size_t p = 0; p < subLength; ++p) {
            for (std::size_t k = 0; k < radix; ++k) {
                const Complex twiddle = root(p * k * (length_ / remaining));  // exp(-2*pi*i*p*k/n)
                // Output k of the r-point DFTs at position p; q runs over contiguous memory.
                for (std::size_t q = 0; q < stride; ++q) {
                    Complex sum(0.0, 0.0);
                    for (std::size_t j = 0; j < radix; ++j) {
                        sum += multiply(source[q + stride * (p + j * subLength)], kernel[j * radix + k]);
                    }
                    target[q + stride * (radix * p + k)] = multiply(sum, twiddle);
                }
            }
        }
        std::swap(source, target);
        remaining = subLength;
        stride *= radix;
    }
    if (source != data) std::copy(source, source + length_, data);
}

void Fft::transform(std::vector<Complex>& data, std::size_t length, bool inverse) {
    if (MixedRadixFft::canHandle(length)) {
        plan_.prepare(length);
        plan_.transform(data.data(), inverse);
    } else {
        bluestein(data, length, inverse);
    }
    if (inverse) {
        for (std::size_t n = 0; n < length; ++n) data[n] /= static_cast<double>(length);
    }
}

// X[k] = chirp[k] * sum_n (x[n] chirp[n]) conj(chirp[k-n]): a convolution, done with FFTs of
// a power-of-two size >= 2N - 1. An inverse DFT is conj(DFT(conj(x))).
void Fft::bluestein(std::vector<Complex>& data, std::size_t length, bool inverse) {
    std::size_t size = 1;
    while (size < 2 * length - 1) size *= 2;
    if (length != chirpLength_) {
        chirp_.resize(length);
        for (std::size_t n = 0; n < length; ++n) {
            // n^2 mod 2N keeps the angle small, so it stays exact for large n.
            const std::uint64_t square = (static_cast<std::uint64_t>(n) * n) % (2 * length);
            chirp_[n] = std::exp(Complex(0.0, -kPi * static_cast<double>(square) / static_cast<double>(length)));
        }
        chirpSpectrum_.assign(size, Complex(0.0, 0.0));
        chirpSpectrum_[0] = std::conj(chirp_[0]);
        for (std::size_t n = 1; n < length; ++n) {
            chirpSpectrum_[n] = std::conj(chirp_[n]);
            chirpSpectrum_[size - n] = std::conj(chirp_[n]);  // negative lags wrap around
        }
        plan_.prepare(size);
        plan_.transform(chirpSpectrum_.data(), false);
        convolution_.resize(size);
        chirpLength_ = length;
    }
    plan_.prepare(size);
    for (std::size_t n = 0; n < size; ++n) {
        if (n < length) {
            const Complex value = inverse ? std::conj(data[n]) : data[n];
            convolution_[n] = multiply(value, chirp_[n]);
        } else {
            convolution_[n] = Complex(0.0, 0.0);  // zero padding up to the FFT size
        }
    }
    plan_.transform(convolution_.data(), false);
    for (std::size_t n = 0; n < size; ++n) convolution_[n] = multiply(convolution_[n], chirpSpectrum_[n]);
    plan_.transform(convolution_.data(), true);
    for (std::size_t k = 0; k < length; ++k) {
        const Complex result = multiply(convolution_[k], chirp_[k]) / static_cast<double>(size);
        data[k] = inverse ? std::conj(result) : result;
    }
}

HilbertEnvelope::HilbertEnvelope(std::size_t frameLength) : spectrum_(frameLength) {
    // Plan for the regular frame length now (transforming zeros), so frames never allocate.
    if (frameLength > 0) fft_.transform(spectrum_, frameLength, false);
}

void HilbertEnvelope::compute(const double* input, std::size_t length, double* envelope) {
    if (length == 0) throw std::invalid_argument("empty signal");
    if (length > spectrum_.size()) spectrum_.resize(length);
    for (std::size_t n = 0; n < length; ++n) spectrum_[n] = Complex(input[n], 0.0);
    fft_.transform(spectrum_, length, false);
    // Analytic signal: keep DC (and Nyquist for even lengths), double positive frequencies,
    // zero the negative ones. Its magnitude is the instantaneous amplitude of the signal.
    const std::size_t positiveEnd = (length % 2 == 0) ? length / 2 : (length + 1) / 2;
    for (std::size_t k = 1; k < positiveEnd; ++k) spectrum_[k] *= 2.0;
    const std::size_t negativeStart = (length % 2 == 0) ? length / 2 + 1 : (length + 1) / 2;
    for (std::size_t k = negativeStart; k < length; ++k) spectrum_[k] = Complex(0.0, 0.0);
    fft_.transform(spectrum_, length, true);
    for (std::size_t n = 0; n < length; ++n) envelope[n] = std::abs(spectrum_[n]);
}

namespace {
int checkedSampleRate(int sampleRate) {
    if (sampleRate <= 0 || sampleRate % 1000 != 0) {
        throw std::invalid_argument("sample rate must be a positive multiple of 1000 Hz");
    }
    return sampleRate;
}
}  // namespace

EnvelopeExtractor::EnvelopeExtractor(int sampleRate, double lowHz, double highHz, std::size_t maxFrameLength)
    : downsampleFactor_(static_cast<std::size_t>(checkedSampleRate(sampleRate) / 1000)),
      bandpass_(designButterworthBandpass(3, lowHz, highHz, sampleRate)),
      lowpass_(designButterworthLowpass(3, 500.0, sampleRate)),
      hilbert_(maxFrameLength),
      signal_(maxFrameLength),
      envelope_(maxFrameLength),
      scratch_(maxFrameLength + 2 * std::max(filtfiltPadLength(bandpass_), filtfiltPadLength(lowpass_))) {
    downsampled_.reserve(maxFrameLength / downsampleFactor_ + 1);
    derivative_.reserve(maxFrameLength / downsampleFactor_ + 1);
}

void EnvelopeExtractor::process(const float* samples, std::size_t length) {
    if (length > signal_.size()) throw std::invalid_argument("frame longer than maxFrameLength");

    // 1. Scale to 16-bit integers like get_env does (y * 32768 -> int16, truncating toward
    //    zero). Values at full scale are clamped instead of wrapping around as numpy does.
    for (std::size_t i = 0; i < length; ++i) {
        float scaled = samples[i] * 32768.0f;
        scaled = std::clamp(scaled, -32768.0f, 32767.0f);
        signal_[i] = static_cast<double>(static_cast<std::int16_t>(scaled));
    }

    // 2. Keep only the USV band, 3. take its amplitude envelope, 4. smooth it below 500 Hz.
    zeroPhaseFilter(bandpass_, signal_.data(), length, signal_.data(), scratch_);
    hilbert_.compute(signal_.data(), length, envelope_.data());
    zeroPhaseFilter(lowpass_, envelope_.data(), length, envelope_.data(), scratch_);

    // 5. Keep every (fs / 1000)-th sample: one envelope value per millisecond.
    const std::size_t count = (length + downsampleFactor_ - 1) / downsampleFactor_;
    downsampled_.resize(count);
    for (std::size_t j = 0; j < count; ++j) downsampled_[j] = envelope_[j * downsampleFactor_];

    // 6. Slope of the envelope (np.gradient): central differences inside, one-sided at the ends.
    derivative_.resize(count);
    if (count < 2) {
        std::fill(derivative_.begin(), derivative_.end(), 0.0);
        return;
    }
    derivative_[0] = downsampled_[1] - downsampled_[0];
    for (std::size_t j = 1; j + 1 < count; ++j) {
        derivative_[j] = (downsampled_[j + 1] - downsampled_[j - 1]) / 2.0;
    }
    derivative_[count - 1] = downsampled_[count - 1] - downsampled_[count - 2];
}

}  // namespace usv
