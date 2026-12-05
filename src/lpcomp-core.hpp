// LPComp lossless stereo 16-bit audio codec core header-only library.
//
// Derived from MLAC (Copyright 2020 Olli Niemitalo, o@iki.fi).
// Lossless-only version with caller-specified input block size and
// variable compressed block size.

#pragma once

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lpcomp {

// Format constants shared by encoder and decoder.
const int NUM_LP_COEFS = 2;
const int RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER = 7;
const int COEF_DIVISOR = 16;
const int COEF_SHIFT = 4;
const int C1_BIAS = 4;
const int C2_BIAS = -8;
const int D0_BIAS = 8;
const int C1_EXPGOLOMBLIKE_PARAMETER = 3;
const int C2_EXPGOLOMBLIKE_PARAMETER = 3;
const int D0_EXPGOLOMBLIKE_PARAMETER = 3;
// Exp-Golomb-like parameter 3 supports signed values in [-4096, 4095] within 23 bits.
const int C1_MIN = -4096;
const int C1_MAX = 4095;
const int C2_MIN = -4096;
const int C2_MAX = 4095;
const int D0_MIN = -4096;
const int D0_MAX = 4095;

// Block coding modes (1 bit).
// MODE_LP: delta + 2nd-order LP on left channel, 2nd-order LP + cross-channel term on right channel.
// MODE_RAW_PCM: uncompressed 16-bit interleaved stereo PCM fallback.
const uint32_t MODE_LP = 0;
const uint32_t MODE_RAW_PCM = 1;

// Header size: 32-bit numSampleTuples + 1-bit mode.
const size_t HEADER_NUM_BITS = 32 + 1;

// Exp-Golomb-like residual parameter encoding for parameters 7..15 (reverse unary).
const int residualExpGolombLikeParameterEncodingNumBits[9] = {8, 8, 7, 6, 5, 4, 3, 2, 1};
const uint32_t residualExpGolombLikeParameterEncodings[9] = {0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01};

const uint32_t bitMasks[17] = {
  0x0000, 0x0001, 0x0003, 0x0007, 0x000f, 0x001f, 0x003f, 0x007f,
  0x00ff, 0x01ff, 0x03ff, 0x07ff, 0x0fff, 0x1fff, 0x3fff, 0x7fff, 0xffff
};

// Maximum number of bytes that encode() can write for a block of numSampleTuples stereo samples.
// Guaranteed by the raw 16-bit PCM fallback mode.
inline size_t maxEncodedBytes(size_t numSampleTuples) {
  return (HEADER_NUM_BITS + numSampleTuples * 32 + 7) / 8;
}

// Read the sample tuple count from a compressed block header.
// Returns false if inputNumBytes is too small to contain the header.
inline bool decodedNumSampleTuples(const uint8_t *input, size_t inputNumBytes, size_t &numSampleTuples) {
  if (inputNumBytes < 4) {
    return false;
  }
  uint32_t n = ((uint32_t)input[0] << 24)
             | ((uint32_t)input[1] << 16)
             | ((uint32_t)input[2] << 8)
             | ((uint32_t)input[3]);
  numSampleTuples = (size_t)n;
  return true;
}

// Return the number of bits needed to represent the smallest signed range [-2^(N-1), 2^(N-1)-1]
// containing value16, clamped below by minBitDepth.
inline int bitDepth16(int16_t value16, int minBitDepth) {
#ifdef __ARM_FEATURE_CLZ
  int32_t value32 = value16;
  if (value32 < 0) {
    value32 = value32 ^ 0xffffffff;
  }
  int bitDepth = 33 - __builtin_clz((uint32_t)value32);
  if (bitDepth < minBitDepth) {
    return minBitDepth;
  }
  return bitDepth;
#else
  uint16_t uval = (uint16_t)value16;
  uint16_t sign = uval & 0x8000u;
  for (int bitDepth = 16; bitDepth >= minBitDepth; bitDepth--) {
    uval <<= 1;
    if ((uval & 0x8000u) != sign) {
      return bitDepth;
    }
  }
  return minBitDepth;
#endif
}

inline int bitDepthToExpGolombLikeNumBits16(int16_t bitDepth, int expGolombLikeParameter) {
  if (bitDepth <= expGolombLikeParameter) {
    return 1 + expGolombLikeParameter;
  } else if (bitDepth == 16) {
    return 2 * bitDepth - expGolombLikeParameter - 1;
  } else {
    return 2 * bitDepth - expGolombLikeParameter;
  }
}

inline int valueToExpGolombLikeNumBits16(int16_t value16, int expGolombLikeParameter) {
  return bitDepthToExpGolombLikeNumBits16(bitDepth16(value16, expGolombLikeParameter), expGolombLikeParameter);
}

// The returned code is at the LSB end of the uint32_t.
inline uint32_t expGolombLikeEncode16(int16_t value16, int expGolombLikeParameter, int maxBitDepth, int &numBits) {
  int bitDepth = bitDepth16(value16, expGolombLikeParameter);
  if (bitDepth <= expGolombLikeParameter) {
    numBits = 1 + expGolombLikeParameter;
    return (uint16_t)value16 & bitMasks[expGolombLikeParameter];
  } else if (bitDepth >= maxBitDepth) {
    numBits = 2 * bitDepth - expGolombLikeParameter - 1;
    return (bitMasks[bitDepth - expGolombLikeParameter + 1] << (bitDepth - 1)) | ((uint16_t)value16 & bitMasks[bitDepth - 1]);
  } else {
    numBits = 2 * bitDepth - expGolombLikeParameter;
    return (bitMasks[bitDepth - expGolombLikeParameter] << bitDepth) | ((uint16_t)value16 & bitMasks[bitDepth - 1]);
  }
}

// expGolombLikeVal must begin at MSB. Trailing bits on the LSB side are ignored.
inline int16_t expGolombLikeDecode16(uint32_t expGolombLikeVal, int expGolombLikeParameter, int maxBitDepth, int &bitDepth) {
  if (!(expGolombLikeVal & 0x80000000u)) {
    bitDepth = expGolombLikeParameter;
    return (int16_t)((int32_t)(expGolombLikeVal << 1) >> (32 - bitDepth));
  }
  for (bitDepth = expGolombLikeParameter + 1; bitDepth < maxBitDepth; bitDepth++) {
    expGolombLikeVal <<= 1;
    if (!(expGolombLikeVal & 0x80000000u)) {
      if (!(expGolombLikeVal & 0x40000000u)) {
        expGolombLikeVal |= 0x80000000u;
      }
      return (int16_t)((int32_t)expGolombLikeVal >> (32 - bitDepth));
    }
  }
  if (expGolombLikeVal & 0x40000000u) {
    expGolombLikeVal &= 0x7fffffffu;
  }
  return (int16_t)((int32_t)expGolombLikeVal >> (32 - bitDepth));
}

class BitStreamWriter {
public:
  uint8_t *output;
  size_t numBitsWritten;

  // Write numBits (1..32) from the LSB end of bits, MSB first.
  void write(uint32_t bits, int numBits) {
    if (numBits <= 0) {
      return;
    }
    bits <<= (32 - numBits); // MSB-align and zero LSBs
    for (;;) {
      if ((numBitsWritten & 7) == 0) {
        output[numBitsWritten >> 3] = (uint8_t)(bits >> 24);
        if (numBits > 8) {
          numBitsWritten += 8;
          bits <<= 8;
          numBits -= 8;
        } else {
          numBitsWritten += (size_t)numBits;
          break;
        }
      } else {
        int numBitsCanWrite = 8 - (int)(numBitsWritten & 7);
        output[numBitsWritten >> 3] |= (uint8_t)(bits >> (32 - numBitsCanWrite));
        if (numBits > numBitsCanWrite) {
          numBits -= numBitsCanWrite;
          bits <<= numBitsCanWrite;
          numBitsWritten += (size_t)numBitsCanWrite;
        } else {
          numBitsWritten += (size_t)numBits;
          break;
        }
      }
    }
  }

  void writeExpGolombLike(int16_t value16, int expGolombLikeParameter, int maxBitDepth = 16) {
    int numBits;
    uint32_t expGolombLike = expGolombLikeEncode16(value16, expGolombLikeParameter, maxBitDepth, numBits);
    write(expGolombLike, numBits);
  }

  void writeResidualExpGolombLikeParameter(int expGolombLikeParameter) {
    int idx = expGolombLikeParameter - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER;
    write(residualExpGolombLikeParameterEncodings[idx], residualExpGolombLikeParameterEncodingNumBits[idx]);
  }

  size_t numBytesWritten() const {
    return (numBitsWritten + 7) / 8;
  }

  explicit BitStreamWriter(uint8_t *output) : output(output), numBitsWritten(0) {}
};

class BitStreamReader {
public:
  const uint8_t *input;
  size_t totalNumBytes;
  size_t numBitsRead;

  uint8_t byteAt(size_t index) const {
    return (index < totalNumBytes) ? input[index] : 0;
  }

  // Read numBits (1..32) to the LSB end of val.
  void read(uint32_t &val, int numBits) {
    val = 0;
    if (numBits <= 0) {
      return;
    }
    for (;;) {
      size_t byteIdx = numBitsRead >> 3;
      if ((numBitsRead & 7) == 0) {
        if (numBits > 8) {
          val = (val << 8) | byteAt(byteIdx);
          numBits -= 8;
          numBitsRead += 8;
        } else {
          val = (val << numBits) | (byteAt(byteIdx) >> (8 - numBits));
          numBitsRead += (size_t)numBits;
          break;
        }
      } else {
        int numBitsToEndOfByte = 8 - (int)(numBitsRead & 7);
        uint32_t byteTail = byteAt(byteIdx) & bitMasks[numBitsToEndOfByte];
        if (numBits > numBitsToEndOfByte) {
          val = (val << numBitsToEndOfByte) | byteTail;
          numBits -= numBitsToEndOfByte;
          numBitsRead += (size_t)numBitsToEndOfByte;
        } else {
          val = (val << numBits) | (byteTail >> (numBitsToEndOfByte - numBits));
          numBitsRead += (size_t)numBits;
          break;
        }
      }
    }
  }

  // Supports exp-Golomb-like encodings up to 25 bits (e.g. parameter >= 6 for full 16-bit values,
  // or parameter == 3 for 13-bit coefficients in [-4096, 4095]).
  void readExpGolombLike(int16_t &val, int expGolombLikeParameter, int maxBitDepth = 16) {
    size_t byteIdx = numBitsRead >> 3;
    uint32_t bitBuf = byteAt(byteIdx);
    for (size_t i = byteIdx + 1; i < byteIdx + 4; i++) {
      bitBuf = (bitBuf << 8) | byteAt(i);
    }
    bitBuf <<= (numBitsRead & 7);
    int bitDepth;
    val = expGolombLikeDecode16(bitBuf, expGolombLikeParameter, maxBitDepth, bitDepth);
    if (bitDepth == expGolombLikeParameter) {
      numBitsRead += (size_t)(1 + expGolombLikeParameter);
    } else if (bitDepth >= maxBitDepth) {
      numBitsRead += (size_t)(2 * bitDepth - expGolombLikeParameter - 1);
    } else {
      numBitsRead += (size_t)(2 * bitDepth - expGolombLikeParameter);
    }
  }

  void readResidualExpGolombLikeParameter(int &expGolombLikeParameter) {
    size_t byteIdx = numBitsRead >> 3;
    uint32_t bitBuf = ((uint32_t)byteAt(byteIdx) << 8) | byteAt(byteIdx + 1);
    bitBuf <<= 16 + (numBitsRead & 7);
#ifdef __ARM_FEATURE_CLZ
    expGolombLikeParameter = __builtin_clz(bitBuf);
    if (expGolombLikeParameter >= 8) {
      expGolombLikeParameter = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER;
      numBitsRead += (size_t)residualExpGolombLikeParameterEncodingNumBits[0];
    } else {
      numBitsRead += (size_t)residualExpGolombLikeParameterEncodingNumBits[8 - expGolombLikeParameter];
      expGolombLikeParameter = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + (8 - expGolombLikeParameter);
    }
#else
    for (expGolombLikeParameter = RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + 8;
         expGolombLikeParameter > RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER;
         expGolombLikeParameter--) {
      if (bitBuf & 0x80000000u) {
        numBitsRead += (size_t)residualExpGolombLikeParameterEncodingNumBits[expGolombLikeParameter - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER];
        return;
      }
      bitBuf <<= 1;
    }
    numBitsRead += (size_t)residualExpGolombLikeParameterEncodingNumBits[0];
#endif
  }

  BitStreamReader(const uint8_t *input, size_t numBytes)
      : input(input), totalNumBytes(numBytes), numBitsRead(0) {}
};

inline int32_t saturate(int32_t value, int32_t minimum, int32_t maximum) {
  if (value > maximum) {
    return maximum;
  } else if (value < minimum) {
    return minimum;
  }
  return value;
}

inline void stabilize2ndOrderPredictor(double &c1, double &c2) {
  if (!std::isfinite(c1) || !std::isfinite(c2)) {
    c1 = 0.0;
    c2 = 0.0;
    return;
  }
  double disc = c1 * c1 + 4.0 * c2;
  if (!std::isfinite(disc)) {
    c1 = 0.0;
    c2 = 0.0;
    return;
  }
  if (disc < 0.0) {
    // Complex conjugate pair of poles; outside the unit circle iff c2 < -1.0.
    if (c2 < -1.0) {
      c1 = -c1 / c2;
      c2 = 1.0 / c2;
    }
  } else {
    // Pair of real poles; reciprocate each pole outside the unit circle.
    double s = std::sqrt(disc) * 0.5;
    double p0, p1;
    if (c1 >= 0.0) {
      p0 = c1 * 0.5 + s;
      p1 = (p0 != 0.0) ? (-c2 / p0) : 0.0;
    } else {
      p1 = c1 * 0.5 - s;
      p0 = (p1 != 0.0) ? (-c2 / p1) : 0.0;
    }
    if (std::fabs(p0) > 1.0) {
      p0 = 1.0 / p0;
    }
    if (std::fabs(p1) > 1.0) {
      p1 = 1.0 / p1;
    }
    c1 = p0 + p1;
    c2 = -p0 * p1;
  }
}

inline int16_t quantizeCoef(double value, int32_t minimum, int32_t maximum) {
  if (!std::isfinite(value)) {
    return 0;
  }
  double scaled = std::round(value * COEF_DIVISOR);
  if (scaled > (double)maximum) {
    return (int16_t)maximum;
  }
  if (scaled < (double)minimum) {
    return (int16_t)minimum;
  }
  return (int16_t)(int32_t)scaled;
}

inline int16_t wrappingAdd16(int16_t a, int16_t b) {
  return (int16_t)((uint16_t)a + (uint16_t)b);
}

inline int16_t wrappingSub16(int16_t a, int16_t b) {
  return (int16_t)((uint16_t)a - (uint16_t)b);
}

inline int bestExpGolombLikeParameter16(const size_t *bitDepthCounts, size_t &bestNumBits, size_t totalCount) {
  int64_t numAboveBase = 0;
  int64_t bestBits = INT64_MAX;
  int64_t total = (int64_t)totalCount;
  int64_t numBits = 16 * total - (int64_t)bitDepthCounts[16 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER];
  for (int i = 16 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER; i >= 0; i--) {
    numBits += numAboveBase;
    numAboveBase += (int64_t)bitDepthCounts[i];
    numBits += numAboveBase;
    if (numBits > bestBits) {
      bestNumBits = (size_t)bestBits;
      return RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER + i;
    }
    bestBits = numBits;
    numBits -= total;
  }
  bestNumBits = (size_t)bestBits;
  return RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER;
}

inline int16_t predict(int16_t xm2, int16_t xc2, int16_t xm1, int16_t xc1) {
  int32_t result = ((int32_t)xm2 * (int32_t)xc2 + (int32_t)xm1 * (int32_t)xc1 + (1 << (COEF_SHIFT - 1))) >> COEF_SHIFT;
  return (int16_t)saturate(result, -0x8000, 0x7fff);
}

inline int16_t predict(int16_t ym2, int16_t yc2, int16_t ym1, int16_t yc1, int16_t x0, int16_t yd0) {
  int32_t result = ((int32_t)ym2 * (int32_t)yc2 + (int32_t)ym1 * (int32_t)yc1 + (int32_t)x0 * (int32_t)yd0 + (1 << (COEF_SHIFT - 1))) >> COEF_SHIFT;
  return (int16_t)saturate(result, -0x8000, 0x7fff);
}

struct LPCoefs {
  int16_t xc2;
  int16_t xc1;
  int16_t yc2;
  int16_t yc1;
  int16_t yd0;
};

class LPCompDecoder {
public:
  // Decode a compressed block into interleaved 16-bit stereo samples.
  // Arguments:
  //   input = pointer to compressed block bytes
  //   inputNumBytes = size of input buffer in bytes
  //   output = pointer to output buffer with room for at least maxNumSampleTuples stereo pairs (2*maxNumSampleTuples int16_t values)
  //   maxNumSampleTuples = capacity of output buffer in stereo sample pairs
  //   numSampleTuplesRead = receives the number of stereo sample pairs decoded
  // Returns:
  //   true on success, false if input is truncated or output buffer is too small.
  bool decode(const uint8_t *input, size_t inputNumBytes, int16_t *output, size_t maxNumSampleTuples, size_t &numSampleTuplesRead) const {
    numSampleTuplesRead = 0;
    if (inputNumBytes < 5) {
      return false;
    }

    BitStreamReader reader(input, inputNumBytes);
    uint32_t numSamples32 = 0;
    reader.read(numSamples32, 32);
    size_t numSampleTuples = (size_t)numSamples32;
    if (numSampleTuples > maxNumSampleTuples) {
      return false;
    }

    uint32_t mode = 0;
    reader.read(mode, 1);

    if (mode == MODE_RAW_PCM) {
      if (reader.numBitsRead + numSampleTuples * 32 > inputNumBytes * 8) {
        return false;
      }
      for (size_t i = 0; i < numSampleTuples; i++) {
        uint32_t valL = 0, valR = 0;
        reader.read(valL, 16);
        reader.read(valR, 16);
        output[i * 2 + 0] = (int16_t)(uint16_t)valL;
        output[i * 2 + 1] = (int16_t)(uint16_t)valR;
      }
      numSampleTuplesRead = numSampleTuples;
      return true;
    }

    // MODE_LP requires at least NUM_LP_COEFS warmup sample tuples.
    if (numSampleTuples < (size_t)NUM_LP_COEFS) {
      return false;
    }

    int16_t xm2 = 0, xm1 = 0, ym2 = 0, ym1 = 0;
    reader.readExpGolombLike(xm2, 14);
    reader.readExpGolombLike(xm1, 14);
    reader.readExpGolombLike(ym2, 14);
    reader.readExpGolombLike(ym1, 14);

    int xrExpGolombLikeParameter = 0;
    int ydrExpGolombLikeParameter = 0;
    int16_t xc1 = 0, xc2 = 0, yc1 = 0, yc2 = 0, yd0 = 0;

    reader.readResidualExpGolombLikeParameter(xrExpGolombLikeParameter);
    reader.readExpGolombLike(xc1, C1_EXPGOLOMBLIKE_PARAMETER);
    xc1 = wrappingAdd16(xc1, C1_BIAS);
    reader.readExpGolombLike(xc2, C2_EXPGOLOMBLIKE_PARAMETER);
    xc2 = wrappingAdd16(xc2, C2_BIAS);

    reader.readResidualExpGolombLikeParameter(ydrExpGolombLikeParameter);
    reader.readExpGolombLike(yc1, C1_EXPGOLOMBLIKE_PARAMETER);
    yc1 = wrappingAdd16(yc1, C1_BIAS);
    reader.readExpGolombLike(yc2, C2_EXPGOLOMBLIKE_PARAMETER);
    yc2 = wrappingAdd16(yc2, C2_BIAS);
    reader.readExpGolombLike(yd0, D0_EXPGOLOMBLIKE_PARAMETER);
    yd0 = wrappingAdd16(yd0, D0_BIAS);

    if (reader.numBitsRead > inputNumBytes * 8) {
      return false;
    }

    // Reconstruct warmup samples directly into output.
    output[0] = xm2;
    output[1] = ym2;
    output[2] = wrappingAdd16(output[0], xm1);
    output[3] = wrappingAdd16(output[1], ym1);

    for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
      int16_t xr = 0, ydr = 0;
      reader.readExpGolombLike(xr, xrExpGolombLikeParameter);
      reader.readExpGolombLike(ydr, ydrExpGolombLikeParameter);
      if (reader.numBitsRead > inputNumBytes * 8) {
        return false;
      }
      int16_t xi = wrappingAdd16(predict(xm2, xc2, xm1, xc1), xr);
      int16_t yi = wrappingAdd16(predict(ym2, yc2, ym1, yc1, xi, yd0), ydr);
      output[2 * i + 0] = wrappingAdd16(output[2 * (i - 1) + 0], xi);
      output[2 * i + 1] = wrappingAdd16(output[2 * (i - 1) + 1], yi);
      xm2 = xm1;
      xm1 = xi;
      ym2 = ym1;
      ym1 = yi;
    }

    numSampleTuplesRead = numSampleTuples;
    return true;
  }
};

class LPCompEncoder {
  std::vector<int16_t> x;
  std::vector<int16_t> y;
  std::vector<int16_t> xr;
  std::vector<int16_t> ydr;

public:
  // Losslessly encode a block of numSampleTuples interleaved 16-bit stereo samples.
  // Arguments:
  //   input = pointer to interleaved stereo 16-bit audio containing numSampleTuples stereo pairs
  //   numSampleTuples = number of stereo sample pairs in this block (must fit in uint32_t)
  //   output = pointer to output buffer with capacity at least maxEncodedBytes(numSampleTuples)
  //   numBitsWritten = optional pointer receiving exact number of bits written
  // Returns:
  //   number of bytes written to output.
  size_t encode(const int16_t *input, size_t numSampleTuples, uint8_t *output, size_t *numBitsWritten = nullptr) {
    BitStreamWriter writer(output);
    const size_t rawNumBits = HEADER_NUM_BITS + numSampleTuples * 32;

    if (numSampleTuples <= (size_t)NUM_LP_COEFS) {
      writer.write((uint32_t)numSampleTuples, 32);
      writer.write(MODE_RAW_PCM, 1);
      for (size_t i = 0; i < numSampleTuples; i++) {
        writer.write((uint16_t)input[i * 2 + 0], 16);
        writer.write((uint16_t)input[i * 2 + 1], 16);
      }
      if (numBitsWritten != nullptr) {
        *numBitsWritten = writer.numBitsWritten;
      }
      return writer.numBytesWritten();
    }

    if (x.size() < numSampleTuples) {
      x.resize(numSampleTuples);
      y.resize(numSampleTuples);
      xr.resize(numSampleTuples);
      ydr.resize(numSampleTuples);
    }

    // First-order delta transform.
    x[0] = input[0];
    y[0] = input[1];
    for (size_t i = 1; i < numSampleTuples; i++) {
      x[i] = wrappingSub16(input[i * 2 + 0], input[(i - 1) * 2 + 0]);
      y[i] = wrappingSub16(input[i * 2 + 1], input[(i - 1) * 2 + 1]);
    }

    // Compute correlation sums over the entire block in one pass.
    const size_t limit = numSampleTuples - (size_t)NUM_LP_COEFS;
    int64_t x0x0 = 0, x0x1 = 0, x0x2 = 0;
    int64_t y0y0 = 0, y0y1 = 0, y0y2 = 0;
    int64_t x2y2 = 0, y1x2 = 0, y0x2 = 0;

    for (size_t j = 0; j < limit; j++) {
      int64_t xj0 = x[j];
      int64_t xj1 = x[j + 1];
      int64_t xj2 = x[j + 2];
      int64_t yj0 = y[j];
      int64_t yj1 = y[j + 1];
      int64_t yj2 = y[j + 2];

      x0x0 += xj0 * xj0;
      x0x1 += xj0 * xj1;
      x0x2 += xj0 * xj2;

      y0y0 += yj0 * yj0;
      y0y1 += yj0 * yj1;
      y0y2 += yj0 * yj2;

      x2y2 += xj2 * yj2;
      y1x2 += yj1 * xj2;
      y0x2 += yj0 * xj2;
    }

    int64_t x1x1 = x0x0 - (int64_t)x[0] * x[0] + (int64_t)x[limit] * x[limit];
    int64_t x2x2 = x1x1 - (int64_t)x[1] * x[1] + (int64_t)x[limit + 1] * x[limit + 1];
    int64_t x1x2 = x0x1 - (int64_t)x[0] * x[1] + (int64_t)x[limit] * x[limit + 1];
    int64_t y1y1 = y0y0 - (int64_t)y[0] * y[0] + (int64_t)y[limit] * y[limit];
    int64_t y1y2 = y0y1 - (int64_t)y[0] * y[1] + (int64_t)y[limit] * y[limit + 1];

    // Solve normal equations in double precision and quantize LP coefficients.
    LPCoefs c;
    double xDivisor = (double)x0x0 * (double)x1x1 - (double)x0x1 * (double)x0x1;
    double xc1f = 0.0, xc2f = 0.0;
    if (xDivisor != 0.0) {
      double xInvDivisor = 1.0 / xDivisor;
      xc1f = ((double)x0x0 * (double)x1x2 - (double)x0x1 * (double)x0x2) * xInvDivisor;
      xc2f = ((double)x0x2 * (double)x1x1 - (double)x0x1 * (double)x1x2) * xInvDivisor;
    }
    stabilize2ndOrderPredictor(xc1f, xc2f);
    c.xc1 = quantizeCoef(xc1f, C1_MIN + C1_BIAS, C1_MAX + C1_BIAS);
    c.xc2 = quantizeCoef(xc2f, C2_MIN + C2_BIAS, C2_MAX + C2_BIAS);

    double yDivisor = 2.0 * (double)y0y1 * (double)y0x2 * (double)y1x2
                    - (double)y0y1 * (double)y0y1 * (double)x2x2
                    + (double)y0y0 * (double)y1y1 * (double)x2x2
                    - (double)y0y0 * (double)y1x2 * (double)y1x2
                    - (double)y0x2 * (double)y0x2 * (double)y1y1;
    double yc1f = 0.0, yc2f = 0.0, yd0f = 0.0;
    if (yDivisor != 0.0) {
      double ydInvDivisor = 1.0 / yDivisor;
      yc1f = ((double)y0y0 * (double)y1y2 * (double)x2x2
            - (double)y0y0 * (double)y1x2 * (double)x2y2
            - (double)y0y1 * (double)y0y2 * (double)x2x2
            + (double)y0y1 * (double)y0x2 * (double)x2y2
            + (double)y0y2 * (double)y0x2 * (double)y1x2
            - (double)y0x2 * (double)y0x2 * (double)y1y2) * ydInvDivisor;
      yc2f = ((double)y0y2 * (double)y1y1 * (double)x2x2
            - (double)y0y2 * (double)y1x2 * (double)y1x2
            - (double)y0y1 * (double)y1y2 * (double)x2x2
            + (double)y0y1 * (double)y1x2 * (double)x2y2
            - (double)y0x2 * (double)y1y1 * (double)x2y2
            + (double)y0x2 * (double)y1y2 * (double)y1x2) * ydInvDivisor;
      yd0f = ((double)y0y0 * (double)y1y1 * (double)x2y2
            - (double)y0y0 * (double)y1y2 * (double)y1x2
            - (double)y0y1 * (double)y0y1 * (double)x2y2
            + (double)y0y1 * (double)y0y2 * (double)y1x2
            + (double)y0y1 * (double)y0x2 * (double)y1y2
            - (double)y0y2 * (double)y0x2 * (double)y1y1) * ydInvDivisor;
    }
    stabilize2ndOrderPredictor(yc1f, yc2f);
    c.yc1 = quantizeCoef(yc1f, C1_MIN + C1_BIAS, C1_MAX + C1_BIAS);
    c.yc2 = quantizeCoef(yc2f, C2_MIN + C2_BIAS, C2_MAX + C2_BIAS);
    c.yd0 = quantizeCoef(yd0f, D0_MIN + D0_BIAS, D0_MAX + D0_BIAS);

    // Compute residuals and bit-depth histograms in one pass.
    size_t xrBitDepthCounts[17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER] = {};
    size_t ydrBitDepthCounts[17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER] = {};
    for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
      xr[i] = wrappingSub16(x[i], predict(x[i - 2], c.xc2, x[i - 1], c.xc1));
      ydr[i] = wrappingSub16(y[i], predict(y[i - 2], c.yc2, y[i - 1], c.yc1, x[i], c.yd0));
      xrBitDepthCounts[bitDepth16(xr[i], RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER) - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]++;
      ydrBitDepthCounts[bitDepth16(ydr[i], RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER) - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]++;
    }

    size_t xrResidualBits = 0, ydrResidualBits = 0;
    int xrParam = bestExpGolombLikeParameter16(xrBitDepthCounts, xrResidualBits, limit);
    int ydrParam = bestExpGolombLikeParameter16(ydrBitDepthCounts, ydrResidualBits, limit);

    size_t lpNumBits =
        HEADER_NUM_BITS
        + (size_t)valueToExpGolombLikeNumBits16(x[0], 14)
        + (size_t)valueToExpGolombLikeNumBits16(x[1], 14)
        + (size_t)valueToExpGolombLikeNumBits16(y[0], 14)
        + (size_t)valueToExpGolombLikeNumBits16(y[1], 14)
        + (size_t)residualExpGolombLikeParameterEncodingNumBits[xrParam - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]
        + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(c.xc1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER)
        + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(c.xc2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER)
        + (size_t)residualExpGolombLikeParameterEncodingNumBits[ydrParam - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]
        + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(c.yc1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER)
        + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(c.yc2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER)
        + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(c.yd0, D0_BIAS), D0_EXPGOLOMBLIKE_PARAMETER)
        + xrResidualBits
        + ydrResidualBits;

    writer.write((uint32_t)numSampleTuples, 32);

    if (lpNumBits <= rawNumBits) {
      writer.write(MODE_LP, 1);
      writer.writeExpGolombLike(x[0], 14);
      writer.writeExpGolombLike(x[1], 14);
      writer.writeExpGolombLike(y[0], 14);
      writer.writeExpGolombLike(y[1], 14);

      writer.writeResidualExpGolombLikeParameter(xrParam);
      writer.writeExpGolombLike(wrappingSub16(c.xc1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER);
      writer.writeExpGolombLike(wrappingSub16(c.xc2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER);

      writer.writeResidualExpGolombLikeParameter(ydrParam);
      writer.writeExpGolombLike(wrappingSub16(c.yc1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER);
      writer.writeExpGolombLike(wrappingSub16(c.yc2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER);
      writer.writeExpGolombLike(wrappingSub16(c.yd0, D0_BIAS), D0_EXPGOLOMBLIKE_PARAMETER);

      for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
        writer.writeExpGolombLike(xr[i], xrParam);
        writer.writeExpGolombLike(ydr[i], ydrParam);
      }
    } else {
      writer.write(MODE_RAW_PCM, 1);
      for (size_t i = 0; i < numSampleTuples; i++) {
        writer.write((uint16_t)input[i * 2 + 0], 16);
        writer.write((uint16_t)input[i * 2 + 1], 16);
      }
    }

    if (numBitsWritten != nullptr) {
      *numBitsWritten = writer.numBitsWritten;
    }
    return writer.numBytesWritten();
  }
};

} // namespace lpcomp
