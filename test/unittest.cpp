// Unit tests for lpcomp-core.hpp and C wrapper library.

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "lpcomp-core.hpp"
#include "liblpcomp-encoder.h"
#include "liblpcomp-decoder.h"

using namespace lpcomp;

static size_t totalExpGolombLikeNumBits16(const size_t *bitDepthCounts, int expGolombLikeParameter) {
  size_t numBits = 0;
  for (int i = 0; i < 17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER; i++) {
    int bitDepth = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + i;
    numBits += bitDepthCounts[i] * (size_t)bitDepthToExpGolombLikeNumBits16((int16_t)bitDepth, expGolombLikeParameter);
  }
  return numBits;
}

static int bruteForceBestExpGolombLikeParameter16(const size_t *bitDepthCounts, size_t &bestNumBits) {
  int bestParam = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER;
  bestNumBits = totalExpGolombLikeNumBits16(bitDepthCounts, RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER);
  for (int p = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + 1; p < 15; p++) {
    size_t numBits = totalExpGolombLikeNumBits16(bitDepthCounts, p);
    if (numBits < bestNumBits) {
      bestParam = p;
      bestNumBits = numBits;
    }
  }
  size_t total = 0;
  for (int i = 0; i < 17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER; i++) {
    total += bitDepthCounts[i];
  }
  size_t rawNumBits = total * 16;
  if (bestNumBits > rawNumBits) {
    bestParam = 15;
    bestNumBits = rawNumBits;
  }
  return bestParam;
}

static bool testBitDepth16() {
  for (int minBitDepth = 1; minBitDepth <= 16; minBitDepth++) {
    for (int trueBitDepth = 1; trueBitDepth <= 16; trueBitDepth++) {
      for (int i = (1 << (trueBitDepth - 1)) >> 1; i < (1 << trueBitDepth) >> 1; i++) {
        for (int negative = 0; negative <= 1; negative++) {
          int j = negative ? (-i - 1) : i;
          int bd = bitDepth16((int16_t)j, minBitDepth);
          int expected = (trueBitDepth < minBitDepth) ? minBitDepth : trueBitDepth;
          if (bd != expected) {
            std::printf("FAIL bitDepth16: minBitDepth=%d, j=%d, got=%d, expected=%d\n", minBitDepth, j, bd, expected);
            return false;
          }
        }
      }
    }
  }
  return true;
}

static bool testExpGolombLikeCode() {
  for (int p = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER; p <= 15; p++) {
    for (int i = -0x8000; i < 0x8000; i++) {
      int numBits = 0;
      uint32_t encoded = expGolombLikeEncode16((int16_t)i, p, 16, numBits);
      int expectedBits = valueToExpGolombLikeNumBits16((int16_t)i, p);
      if (numBits != expectedBits) {
        std::printf("FAIL expGolombLike numBits: p=%d, i=%d, got=%d, expected=%d\n", p, i, numBits, expectedBits);
        return false;
      }
      uint32_t aligned = encoded << (32 - numBits);
      uint32_t padding = (numBits == 32) ? 0u : ((uint32_t)std::rand() & ((1u << (32 - numBits)) - 1u));
      aligned |= padding;
      int bitDepth = 0;
      int16_t decoded = expGolombLikeDecode16(aligned, p, 16, bitDepth);
      if (decoded != (int16_t)i) {
        std::printf("FAIL expGolombLike decode: p=%d, i=%d, decoded=%d\n", p, i, decoded);
        return false;
      }
    }
  }
  // Also test coefficient range [-4096, 4095] with parameter 3.
  for (int i = C1_MIN; i <= C1_MAX; i++) {
    int numBits = 0;
    uint32_t encoded = expGolombLikeEncode16((int16_t)i, C1_EXPGOLOMBLIKE_PARAMETER, 16, numBits);
    if (numBits > 25) {
      std::printf("FAIL coef expGolombLike numBits > 25: i=%d, numBits=%d\n", i, numBits);
      return false;
    }
    uint32_t aligned = encoded << (32 - numBits);
    int bitDepth = 0;
    int16_t decoded = expGolombLikeDecode16(aligned, C1_EXPGOLOMBLIKE_PARAMETER, 16, bitDepth);
    if (decoded != (int16_t)i) {
      std::printf("FAIL coef expGolombLike decode: i=%d, decoded=%d\n", i, decoded);
      return false;
    }
  }
  return true;
}

static bool testBestExpGolombLikeParameter() {
  for (int iter = 0; iter < 5000; iter++) {
    size_t counts[17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER] = {};
    size_t total = 1 + (size_t)(std::rand() % 500);
    int minBD = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + (std::rand() % (17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER));
    int maxBD = minBD + (std::rand() % (17 - minBD));
    for (size_t i = 0; i < total; i++) {
      int bd = minBD + (std::rand() % (1 + maxBD - minBD));
      counts[bd - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]++;
    }
    size_t bruteBits = 0, fastBits = 0;
    int bruteParam = bruteForceBestExpGolombLikeParameter16(counts, bruteBits);
    int fastParam = bestExpGolombLikeParameter16(counts, fastBits, total);
    if (fastParam != bruteParam || fastBits != bruteBits) {
      std::printf("FAIL bestExpGolombLikeParameter16: fast=(%d,%zu) brute=(%d,%zu)\n",
                  fastParam, fastBits, bruteParam, bruteBits);
      return false;
    }
  }
  return true;
}

static bool testBitStreamReadWrite() {
  for (size_t bufLen = 4; bufLen < 80; bufLen++) {
    std::vector<uint8_t> buf(bufLen, 0);
    std::vector<uint32_t> values;
    std::vector<int> widths;
    BitStreamWriter writer(buf.data());
    size_t totalBits = 0;
    while (true) {
      int w = (std::rand() % 32) + 1; // 1..32 including full 32-bit at arbitrary alignments
      if (totalBits + (size_t)w > bufLen * 8) {
        break;
      }
      uint32_t v = ((uint32_t)std::rand() << 16) ^ (uint32_t)std::rand();
      if (w < 32) {
        v &= (1u << w) - 1u;
      }
      values.push_back(v);
      widths.push_back(w);
      writer.write(v, w);
      totalBits += (size_t)w;
    }
    BitStreamReader reader(buf.data(), bufLen);
    for (size_t i = 0; i < values.size(); i++) {
      uint32_t got = 0;
      reader.read(got, widths[i]);
      if (got != values[i]) {
        std::printf("FAIL BitStream read/write: i=%zu, width=%d, expected=%u, got=%u\n",
                    i, widths[i], values[i], got);
        return false;
      }
    }
  }
  return true;
}

static bool testResidualParameterReadWrite() {
  std::vector<uint8_t> buf(64, 0);
  std::vector<int> params;
  BitStreamWriter writer(buf.data());
  while (writer.numBitsWritten + 8 <= buf.size() * 8) {
    int p = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + (std::rand() % 9);
    params.push_back(p);
    writer.writeResidualExpGolombLikeParameter(p);
  }
  BitStreamReader reader(buf.data(), buf.size());
  for (size_t i = 0; i < params.size(); i++) {
    int got = 0;
    reader.readResidualExpGolombLikeParameter(got);
    if (got != params[i]) {
      std::printf("FAIL residual param read/write: i=%zu, expected=%d, got=%d\n", i, params[i], got);
      return false;
    }
  }
  return true;
}

static bool verifyRoundTrip(LPCompEncoder &encoder, const LPCompDecoder &decoder,
                            const std::vector<int16_t> &source, const char *label,
                            size_t *outBytes = nullptr) {
  size_t numTuples = source.size() / 2;
  size_t maxBytes = maxEncodedBytes(numTuples);
  std::vector<uint8_t> encoded(maxBytes, 0xAA);
  size_t numBitsWritten = 0;
  size_t numBytesWritten = encoder.encode(source.data(), numTuples, encoded.data(), &numBitsWritten);
  if (numBytesWritten > maxBytes) {
    std::printf("FAIL [%s]: numBytesWritten=%zu > maxBytes=%zu\n", label, numBytesWritten, maxBytes);
    return false;
  }
  if (numBytesWritten != (numBitsWritten + 7) / 8) {
    std::printf("FAIL [%s]: numBytesWritten=%zu != ceil(numBitsWritten=%zu / 8)\n",
                label, numBytesWritten, numBitsWritten);
    return false;
  }

  size_t headerTuples = 0;
  if (!decodedNumSampleTuples(encoded.data(), numBytesWritten, headerTuples) || headerTuples != numTuples) {
    std::printf("FAIL [%s]: headerTuples=%zu != numTuples=%zu\n", label, headerTuples, numTuples);
    return false;
  }

  std::vector<int16_t> decoded(source.size(), 0);
  size_t numTuplesRead = 0;
  if (!decoder.decode(encoded.data(), numBytesWritten, decoded.data(), numTuples, numTuplesRead)) {
    std::printf("FAIL [%s]: decode returned false (numTuples=%zu, numBytes=%zu)\n", label, numTuples, numBytesWritten);
    return false;
  }
  if (numTuplesRead != numTuples) {
    std::printf("FAIL [%s]: numTuplesRead=%zu != numTuples=%zu\n", label, numTuplesRead, numTuples);
    return false;
  }
  for (size_t i = 0; i < source.size(); i++) {
    if (decoded[i] != source[i]) {
      std::printf("FAIL [%s]: sample mismatch at %zu: expected=%d, got=%d\n", label, i, source[i], decoded[i]);
      return false;
    }
  }
  if (outBytes != nullptr) {
    *outBytes = numBytesWritten;
  }
  return true;
}

static bool testBlockSizesAndEdgeCases() {
  LPCompEncoder encoder;
  LPCompDecoder decoder;

  const size_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 16, 60, 121, 256, 1024, 4096, 16384};
  for (size_t s : sizes) {
    // 1. Silence (all zeros)
    std::vector<int16_t> zeros(s * 2, 0);
    if (!verifyRoundTrip(encoder, decoder, zeros, "zeros")) return false;

    // 2. Constant non-zero
    std::vector<int16_t> constant(s * 2);
    for (size_t i = 0; i < s; i++) {
      constant[2 * i] = 12345;
      constant[2 * i + 1] = -23456;
    }
    if (!verifyRoundTrip(encoder, decoder, constant, "constant")) return false;

    // 3. Extreme alternating INT16_MIN / INT16_MAX (exercises 16-bit delta wrap-around)
    std::vector<int16_t> extremes(s * 2);
    for (size_t i = 0; i < s; i++) {
      extremes[2 * i] = (i & 1) ? INT16_MAX : INT16_MIN;
      extremes[2 * i + 1] = (i & 1) ? INT16_MIN : INT16_MAX;
    }
    if (!verifyRoundTrip(encoder, decoder, extremes, "extremes")) return false;

    // 4. Incompressible white noise (exercises raw PCM fallback)
    std::vector<int16_t> noise(s * 2);
    for (size_t i = 0; i < s * 2; i++) {
      noise[i] = (int16_t)(std::rand() & 0xffff);
    }
    if (!verifyRoundTrip(encoder, decoder, noise, "noise")) return false;

    // 5. Smooth correlated stereo sine wave (exercises LP compression)
    std::vector<int16_t> sine(s * 2);
    for (size_t i = 0; i < s; i++) {
      double t = (double)i;
      double l = 16000.0 * std::sin(0.05 * t) + 4000.0 * std::sin(0.17 * t + 0.3);
      double r = 0.8 * l + 2000.0 * std::cos(0.05 * t);
      sine[2 * i] = (int16_t)std::llround(l);
      sine[2 * i + 1] = (int16_t)std::llround(r);
    }
    size_t encodedBytes = 0;
    if (!verifyRoundTrip(encoder, decoder, sine, "sine", &encodedBytes)) return false;
    if (s >= 256) {
      size_t rawBytes = s * 4;
      if (encodedBytes >= rawBytes) {
        std::printf("FAIL [sine]: expected compression for s=%zu, got %zu >= %zu\n", s, encodedBytes, rawBytes);
        return false;
      }
    }
  }
  return true;
}

static bool testRandomizedSignals() {
  LPCompEncoder encoder;
  LPCompDecoder decoder;
  const size_t blockSizes[] = {3, 4, 15, 60, 121, 512, 2048};

  for (int trial = 0; trial < 2000; trial++) {
    size_t n = blockSizes[trial % (sizeof(blockSizes) / sizeof(blockSizes[0]))];
    std::vector<double> audio(n * 2, 0.0);

    int numImpulses = std::rand() % 10;
    for (int j = 0; j < numImpulses; j++) {
      size_t pos = (size_t)std::rand() % n;
      audio[pos * 2] += std::rand() / (RAND_MAX * 2.0) - 0.5;
      audio[pos * 2 + 1] += std::rand() / (RAND_MAX * 2.0) - 0.5;
    }

    int numSines = std::rand() % 8;
    for (int j = 0; j < numSines; j++) {
      double phaseL = (std::rand() / (double)RAND_MAX) * M_PI;
      double phaseR = (std::rand() / (double)RAND_MAX) * M_PI;
      double ampL = std::rand() / (double)RAND_MAX;
      double ampR = std::rand() / (double)RAND_MAX;
      double w = (std::rand() / (double)RAND_MAX) * M_PI;
      for (size_t i = 0; i < n; i++) {
        audio[i * 2] += std::sin(phaseL + (double)i * w) * ampL;
        audio[i * 2 + 1] += std::sin(phaseR + (double)i * w) * ampR;
      }
    }

    double normFactor = std::pow(2.0, (std::rand() % 1600) / 100.0);
    std::vector<int16_t> source(n * 2);
    for (size_t i = 0; i < n * 2; i++) {
      double v = audio[i] * normFactor;
      if (v > 32767.0) v = 32767.0;
      if (v < -32768.0) v = -32768.0;
      source[i] = (int16_t)v;
    }

    if (!verifyRoundTrip(encoder, decoder, source, "randomized")) {
      return false;
    }
  }
  return true;
}

static bool testStabilize2ndOrderPredictor() {
  auto approxEq = [](double a, double b) { return std::fabs(a - b) < 1e-12; };

  // Stable complex poles (r = 0.5, c2 = -0.25) -> unchanged.
  {
    double c1 = 0.5, c2 = -0.25;
    stabilize2ndOrderPredictor(c1, c2);
    if (!approxEq(c1, 0.5) || !approxEq(c2, -0.25)) {
      std::printf("FAIL stabilize stable complex: got (%f, %f)\n", c1, c2);
      return false;
    }
  }
  // Unstable complex poles (p = 2*e^{±i*pi/3} => c1 = 2, c2 = -4) -> p' = 0.5*e^{±i*pi/3} => c1 = 0.5, c2 = -0.25.
  {
    double c1 = 2.0, c2 = -4.0;
    stabilize2ndOrderPredictor(c1, c2);
    if (!approxEq(c1, 0.5) || !approxEq(c2, -0.25)) {
      std::printf("FAIL stabilize unstable complex: got (%f, %f)\n", c1, c2);
      return false;
    }
  }
  // One unstable real pole, one stable real pole (p0 = 2, p1 = -0.5 => c1 = 1.5, c2 = 1.0)
  // -> p0' = 0.5, p1' = -0.5 => c1 = 0.0, c2 = 0.25.
  {
    double c1 = 1.5, c2 = 1.0;
    stabilize2ndOrderPredictor(c1, c2);
    if (!approxEq(c1, 0.0) || !approxEq(c2, 0.25)) {
      std::printf("FAIL stabilize mixed real: got (%f, %f)\n", c1, c2);
      return false;
    }
  }
  // Two unstable real poles (p0 = 2, p1 = -4 => c1 = -2, c2 = 8)
  // -> p0' = 0.5, p1' = -0.25 => c1 = 0.25, c2 = 0.125.
  {
    double c1 = -2.0, c2 = 8.0;
    stabilize2ndOrderPredictor(c1, c2);
    if (!approxEq(c1, 0.25) || !approxEq(c2, 0.125)) {
      std::printf("FAIL stabilize both unstable real: got (%f, %f)\n", c1, c2);
      return false;
    }
  }
  // Non-finite inputs -> (0, 0).
  {
    double c1 = INFINITY, c2 = -1.0;
    stabilize2ndOrderPredictor(c1, c2);
    if (c1 != 0.0 || c2 != 0.0) {
      std::printf("FAIL stabilize inf: got (%f, %f)\n", c1, c2);
      return false;
    }
  }
  return true;
}

static bool testErrorHandlingAndCWrapper() {
  const size_t n = 128;
  std::vector<int16_t> source(n * 2);
  for (size_t i = 0; i < n; i++) {
    source[2 * i] = (int16_t)(std::sin(0.1 * (double)i) * 10000.0);
    source[2 * i + 1] = (int16_t)(std::sin(0.1 * (double)i + 0.2) * 10000.0);
  }

  size_t maxBytes = lpcomp_max_encoded_bytes(n);
  std::vector<uint8_t> encoded(maxBytes, 0);
  size_t bits = 0;
  size_t bytes = lpcomp_encode(source.data(), n, encoded.data(), &bits);

  size_t headerCount = 0;
  if (!lpcomp_decoded_num_sample_tuples(encoded.data(), bytes, &headerCount) || headerCount != n) {
    std::printf("FAIL C wrapper header count\n");
    return false;
  }

  // Output buffer too small should fail.
  std::vector<int16_t> smallOut((n - 1) * 2, 0);
  size_t decodedCount = 0;
  if (lpcomp_decode(encoded.data(), bytes, smallOut.data(), n - 1, &decodedCount) != 0) {
    std::printf("FAIL C wrapper should reject too-small output buffer\n");
    return false;
  }

  // Truncated input should fail.
  std::vector<int16_t> out(n * 2, 0);
  if (lpcomp_decode(encoded.data(), 3, out.data(), n, &decodedCount) != 0) {
    std::printf("FAIL C wrapper should reject 3-byte input\n");
    return false;
  }
  if (bytes > 5 && lpcomp_decode(encoded.data(), bytes / 2, out.data(), n, &decodedCount) != 0) {
    std::printf("FAIL C wrapper should reject truncated input\n");
    return false;
  }

  // Valid decode should succeed and match exactly.
  if (lpcomp_decode(encoded.data(), bytes, out.data(), n, &decodedCount) != 1 || decodedCount != n) {
    std::printf("FAIL C wrapper valid decode\n");
    return false;
  }
  if (std::memcmp(source.data(), out.data(), source.size() * sizeof(int16_t)) != 0) {
    std::printf("FAIL C wrapper round-trip mismatch\n");
    return false;
  }
  return true;
}

int main() {
  std::srand(1522866229u);

  struct TestCase {
    const char *name;
    bool (*fn)();
  };
  const TestCase tests[] = {
    {"bitDepth16", testBitDepth16},
    {"expGolombLikeCode", testExpGolombLikeCode},
    {"bestExpGolombLikeParameter", testBestExpGolombLikeParameter},
    {"bitStreamReadWrite", testBitStreamReadWrite},
    {"residualParameterReadWrite", testResidualParameterReadWrite},
    {"blockSizesAndEdgeCases", testBlockSizesAndEdgeCases},
    {"randomizedSignals", testRandomizedSignals},
    {"stabilize2ndOrderPredictor", testStabilize2ndOrderPredictor},
    {"errorHandlingAndCWrapper", testErrorHandlingAndCWrapper},
  };

  bool allPass = true;
  for (const auto &t : tests) {
    bool ok = t.fn();
    std::printf("%-30s %s\n", t.name, ok ? "PASS" : "FAIL");
    if (!ok) {
      allPass = false;
    }
  }
  return allPass ? 0 : 1;
}
