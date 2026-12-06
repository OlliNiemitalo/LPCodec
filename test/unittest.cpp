// Unit tests for lpcodec-core.hpp and C wrapper library.

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "lpcodec-core.hpp"
#include "liblpcodec-encoder.h"
#include "liblpcodec-decoder.h"

using namespace lpcodec;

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

static bool verifyRoundTrip(LPCodecEncoder &encoder, LPCodecDecoder &decoder,
                            const std::vector<int16_t> &src, size_t numRows, size_t numCols,
                            const char *label, size_t *outBytes = nullptr) {
  size_t maxBytes = maxEncodedBytes(numRows, numCols);
  std::vector<uint8_t> encoded(maxBytes, 0xAA);
  size_t numBitsWritten = 0;
  size_t numBytesWritten = encoder.encode(src.data(), numRows, numCols, encoded.data(), &numBitsWritten);
  if (numBytesWritten > maxBytes) {
    std::printf("FAIL [%s]: numBytesWritten=%zu > maxBytes=%zu\n", label, numBytesWritten, maxBytes);
    return false;
  }
  if (numBytesWritten != (numBitsWritten + 7) / 8) {
    std::printf("FAIL [%s]: numBytesWritten=%zu != ceil(numBitsWritten=%zu / 8)\n",
                label, numBytesWritten, numBitsWritten);
    return false;
  }

  size_t headerRows = 0, headerCols = 0;
  if (!decodedShape(encoded.data(), numBytesWritten, headerRows, headerCols) ||
      headerRows != numRows || headerCols != numCols) {
    std::printf("FAIL [%s]: header=(%zu,%zu) != expected=(%zu,%zu)\n",
                label, headerRows, headerCols, numRows, numCols);
    return false;
  }

  std::vector<int16_t> dst(src.size(), 0);
  size_t decodedRows = 0, decodedCols = 0;
  if (!decoder.decode(encoded.data(), numBytesWritten, dst.data(), dst.size(), decodedRows, decodedCols)) {
    std::printf("FAIL [%s]: decode returned false (shape=(%zu,%zu), nbytes=%zu)\n",
                label, numRows, numCols, numBytesWritten);
    return false;
  }
  if (decodedRows != numRows || decodedCols != numCols) {
    std::printf("FAIL [%s]: decoded=(%zu,%zu) != expected=(%zu,%zu)\n",
                label, decodedRows, decodedCols, numRows, numCols);
    return false;
  }
  for (size_t i = 0; i < src.size(); i++) {
    if (dst[i] != src[i]) {
      std::printf("FAIL [%s]: element mismatch at %zu (cols=%zu): expected=%d, got=%d\n",
                  label, i, numCols, src[i], dst[i]);
      return false;
    }
  }
  if (outBytes != nullptr) {
    *outBytes = numBytesWritten;
  }
  return true;
}

static bool testChunkShapesAndEdgeCasesForCols(size_t numCols) {
  LPCodecEncoder encoder;
  LPCodecDecoder decoder;

  const size_t rowCounts[] = {0, 1, 2, 3, 4, 5, 7, 16, 60, 121, 256, 1024, 4096};
  for (size_t numRows : rowCounts) {
    // 1. All zeros
    std::vector<int16_t> zeros(numRows * numCols, 0);
    if (!verifyRoundTrip(encoder, decoder, zeros, numRows, numCols, "zeros")) return false;

    // 2. Constant non-zero per column
    std::vector<int16_t> constant(numRows * numCols);
    for (size_t i = 0; i < numRows; i++) {
      for (size_t c = 0; c < numCols; c++) {
        constant[i * numCols + c] = (int16_t)(12345 - (int)c * 7777);
      }
    }
    if (!verifyRoundTrip(encoder, decoder, constant, numRows, numCols, "constant")) return false;

    // 3. Extreme alternating INT16_MIN / INT16_MAX (exercises 16-bit delta wrap-around)
    std::vector<int16_t> extremes(numRows * numCols);
    for (size_t i = 0; i < numRows; i++) {
      for (size_t c = 0; c < numCols; c++) {
        extremes[i * numCols + c] = ((i + c) & 1) ? INT16_MAX : INT16_MIN;
      }
    }
    if (!verifyRoundTrip(encoder, decoder, extremes, numRows, numCols, "extremes")) return false;

    // 4. Incompressible white noise (exercises raw fallback)
    std::vector<int16_t> noise(numRows * numCols);
    for (size_t i = 0; i < numRows * numCols; i++) {
      noise[i] = (int16_t)(std::rand() & 0xffff);
    }
    if (!verifyRoundTrip(encoder, decoder, noise, numRows, numCols, "noise")) return false;

    // 5. Smooth correlated 2D array (each column c correlates with column c - 1)
    std::vector<int16_t> sine(numRows * numCols);
    for (size_t i = 0; i < numRows; i++) {
      double t = (double)i;
      double prev = 0.0;
      for (size_t c = 0; c < numCols; c++) {
        double v = (c == 0)
            ? (16000.0 * std::sin(0.05 * t) + 4000.0 * std::sin(0.17 * t + 0.3))
            : (0.8 * prev + 2000.0 * std::cos(0.05 * t + 0.4 * (double)c));
        sine[i * numCols + c] = (int16_t)std::llround(v);
        prev = v;
      }
    }
    size_t encodedBytes = 0;
    if (!verifyRoundTrip(encoder, decoder, sine, numRows, numCols, "sine", &encodedBytes)) return false;
    if (numCols > 0 && numRows >= 256) {
      size_t rawBytes = numRows * numCols * 2;
      if (encodedBytes >= rawBytes) {
        std::printf("FAIL [sine]: expected compression for shape=(%zu,%zu), got %zu >= %zu\n",
                    numRows, numCols, encodedBytes, rawBytes);
        return false;
      }
    }
  }
  return true;
}

static bool testChunkShapesAndEdgeCases() {
  const size_t colCounts[] = {0, 1, 2, 3, 5};
  for (size_t c : colCounts) {
    if (!testChunkShapesAndEdgeCasesForCols(c)) {
      return false;
    }
  }
  return true;
}

static bool testRandomizedChunks() {
  LPCodecEncoder encoder;
  LPCodecDecoder decoder;
  const size_t rowCounts[] = {3, 4, 15, 60, 121, 512, 2048};
  const size_t colCounts[] = {1, 2, 3, 4};

  for (int trial = 0; trial < 2000; trial++) {
    size_t numRows = rowCounts[trial % (sizeof(rowCounts) / sizeof(rowCounts[0]))];
    size_t numCols = colCounts[(trial / 7) % (sizeof(colCounts) / sizeof(colCounts[0]))];
    std::vector<double> data(numRows * numCols, 0.0);

    int numImpulses = std::rand() % 10;
    for (int j = 0; j < numImpulses; j++) {
      size_t pos = (size_t)std::rand() % numRows;
      for (size_t c = 0; c < numCols; c++) {
        data[pos * numCols + c] += std::rand() / (RAND_MAX * 2.0) - 0.5;
      }
    }

    int numSines = std::rand() % 8;
    for (int j = 0; j < numSines; j++) {
      double w = (std::rand() / (double)RAND_MAX) * M_PI;
      std::vector<double> phases(numCols), amps(numCols);
      for (size_t c = 0; c < numCols; c++) {
        phases[c] = (std::rand() / (double)RAND_MAX) * M_PI;
        amps[c] = std::rand() / (double)RAND_MAX;
      }
      for (size_t i = 0; i < numRows; i++) {
        for (size_t c = 0; c < numCols; c++) {
          data[i * numCols + c] += std::sin(phases[c] + (double)i * w) * amps[c];
        }
      }
    }

    double normFactor = std::pow(2.0, (std::rand() % 1600) / 100.0);
    std::vector<int16_t> src(numRows * numCols);
    for (size_t i = 0; i < numRows * numCols; i++) {
      double v = data[i] * normFactor;
      if (v > 32767.0) v = 32767.0;
      if (v < -32768.0) v = -32768.0;
      src[i] = (int16_t)v;
    }

    if (!verifyRoundTrip(encoder, decoder, src, numRows, numCols, "randomized")) {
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
  const size_t colCounts[] = {1, 2, 3};
  const size_t numRows = 128;

  for (size_t numCols : colCounts) {
    std::vector<int16_t> src(numRows * numCols);
    for (size_t i = 0; i < numRows; i++) {
      for (size_t c = 0; c < numCols; c++) {
        src[i * numCols + c] = (int16_t)(std::sin(0.1 * (double)i + 0.2 * (double)c) * 10000.0);
      }
    }

    size_t maxBytes = lpcodec_max_encoded_bytes(numRows, numCols);
    std::vector<uint8_t> encoded(maxBytes, 0);
    size_t bits = 0;
    size_t nbytes = lpcodec_encode(src.data(), numRows, numCols, encoded.data(), &bits);

    size_t headerRows = 0, headerCols = 0;
    if (!lpcodec_decoded_shape(encoded.data(), nbytes, &headerRows, &headerCols) ||
        headerRows != numRows || headerCols != numCols) {
      std::printf("FAIL C wrapper decoded shape (cols=%zu)\n", numCols);
      return false;
    }

    // Output buffer too small should fail.
    std::vector<int16_t> smallDst(numRows * numCols - 1, 0);
    size_t decodedRows = 0, decodedCols = 0;
    if (lpcodec_decode(encoded.data(), nbytes, smallDst.data(), smallDst.size(), &decodedRows, &decodedCols) != 0) {
      std::printf("FAIL C wrapper should reject too-small dst buffer (cols=%zu)\n", numCols);
      return false;
    }

    // Truncated input should fail.
    std::vector<int16_t> dst(numRows * numCols, 0);
    if (lpcodec_decode(encoded.data(), 7, dst.data(), dst.size(), &decodedRows, &decodedCols) != 0) {
      std::printf("FAIL C wrapper should reject 7-byte input (cols=%zu)\n", numCols);
      return false;
    }
    if (nbytes > 9 && lpcodec_decode(encoded.data(), nbytes / 2, dst.data(), dst.size(), &decodedRows, &decodedCols) != 0) {
      std::printf("FAIL C wrapper should reject truncated input (cols=%zu)\n", numCols);
      return false;
    }

    // Valid decode should succeed and match exactly.
    if (lpcodec_decode(encoded.data(), nbytes, dst.data(), dst.size(), &decodedRows, &decodedCols) != 1 ||
        decodedRows != numRows || decodedCols != numCols) {
      std::printf("FAIL C wrapper valid decode (cols=%zu)\n", numCols);
      return false;
    }
    if (std::memcmp(src.data(), dst.data(), src.size() * sizeof(int16_t)) != 0) {
      std::printf("FAIL C wrapper round-trip mismatch (cols=%zu)\n", numCols);
      return false;
    }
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
    {"chunkShapesAndEdgeCases", testChunkShapesAndEdgeCases},
    {"randomizedChunks", testRandomizedChunks},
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
