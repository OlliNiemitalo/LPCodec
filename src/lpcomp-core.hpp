// LPComp lossless multi-channel 16-bit codec core header-only library.
//
// Derived from MLAC (Copyright 2020 Olli Niemitalo, o@iki.fi).
// Lossless-only version supporting arbitrary channel counts, caller-specified
// input block size, and variable compressed block size.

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
// MODE_LP: delta + 2nd-order LP on channel 0; for each channel c >= 1, 2nd-order LP + cross-channel term from channel c - 1.
// MODE_RAW: uncompressed 16-bit interleaved multi-channel sample fallback.
const uint32_t MODE_LP = 0;
const uint32_t MODE_RAW = 1;

// Header size: 32-bit numSampleTuples + 32-bit numChannels + 1-bit mode.
const size_t HEADER_NUM_BITS = 32 + 32 + 1;

// Exp-Golomb-like residual parameter encoding for parameters 7..15 (reverse unary).
const int residualExpGolombLikeParameterEncodingNumBits[9] = {8, 8, 7, 6, 5, 4, 3, 2, 1};
const uint32_t residualExpGolombLikeParameterEncodings[9] = {0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01};

const uint32_t bitMasks[17] = {
  0x0000, 0x0001, 0x0003, 0x0007, 0x000f, 0x001f, 0x003f, 0x007f,
  0x00ff, 0x01ff, 0x03ff, 0x07ff, 0x0fff, 0x1fff, 0x3fff, 0x7fff, 0xffff
};

// Maximum number of bytes that encode() can write for a block of numSampleTuples x numChannels 16-bit samples.
// Guaranteed by the raw 16-bit fallback mode.
inline size_t maxEncodedBytes(size_t numSampleTuples, size_t numChannels) {
  return (HEADER_NUM_BITS + numSampleTuples * numChannels * 16 + 7) / 8;
}

// Read the sample tuple count and channel count from a compressed block header.
// Returns false if inputNumBytes is too small to contain the header.
inline bool decodedHeader(const uint8_t *input, size_t inputNumBytes, size_t &numSampleTuples, size_t &numChannels) {
  if (inputNumBytes < 8) {
    return false;
  }
  uint32_t n = ((uint32_t)input[0] << 24)
             | ((uint32_t)input[1] << 16)
             | ((uint32_t)input[2] << 8)
             | ((uint32_t)input[3]);
  uint32_t c = ((uint32_t)input[4] << 24)
             | ((uint32_t)input[5] << 16)
             | ((uint32_t)input[6] << 8)
             | ((uint32_t)input[7]);
  numSampleTuples = (size_t)n;
  numChannels = (size_t)c;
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

struct ChannelLPParams {
  int param;
  int16_t c1;
  int16_t c2;
  int16_t d0; // Unused for channel 0
};

class LPCompDecoder {
  std::vector<int16_t> dm2;
  std::vector<int16_t> dm1;
  std::vector<ChannelLPParams> chParams;

public:
  // Decode a compressed block into interleaved 16-bit multi-channel samples.
  // Arguments:
  //   input = pointer to compressed block bytes
  //   inputNumBytes = size of input buffer in bytes
  //   output = pointer to output buffer with room for at least maxNumSamples int16_t values
  //   maxNumSamples = capacity of output buffer in int16_t elements (>= numSampleTuples * numChannels)
  //   numSampleTuplesRead = receives the number of multi-channel sample tuples decoded
  //   numChannelsRead = receives the number of channels decoded
  // Returns:
  //   true on success, false if input is truncated or output buffer is too small.
  bool decode(const uint8_t *input, size_t inputNumBytes, int16_t *output, size_t maxNumSamples,
              size_t &numSampleTuplesRead, size_t &numChannelsRead) {
    numSampleTuplesRead = 0;
    numChannelsRead = 0;
    if (inputNumBytes < 9) {
      return false;
    }

    BitStreamReader reader(input, inputNumBytes);
    uint32_t numSamples32 = 0;
    uint32_t numChannels32 = 0;
    reader.read(numSamples32, 32);
    reader.read(numChannels32, 32);
    size_t numSampleTuples = (size_t)numSamples32;
    size_t numChannels = (size_t)numChannels32;
    if (numChannels > 0 && numSampleTuples > maxNumSamples / numChannels) {
      return false;
    }

    uint32_t mode = 0;
    reader.read(mode, 1);

    if (mode == MODE_RAW) {
      size_t totalSamples = numSampleTuples * numChannels;
      size_t remainingBits = inputNumBytes * 8 - reader.numBitsRead;
      if (totalSamples > remainingBits / 16) {
        return false;
      }
      for (size_t i = 0; i < totalSamples; i++) {
        uint32_t val = 0;
        reader.read(val, 16);
        output[i] = (int16_t)(uint16_t)val;
      }
      numSampleTuplesRead = numSampleTuples;
      numChannelsRead = numChannels;
      return true;
    }

    // MODE_LP requires at least 1 channel and NUM_LP_COEFS warmup sample tuples.
    if (numChannels == 0 || numSampleTuples < (size_t)NUM_LP_COEFS) {
      return false;
    }

    if (dm2.size() < numChannels) {
      dm2.resize(numChannels);
      dm1.resize(numChannels);
      chParams.resize(numChannels);
    }

    for (size_t c = 0; c < numChannels; c++) {
      reader.readExpGolombLike(dm2[c], 14);
      reader.readExpGolombLike(dm1[c], 14);
    }

    for (size_t c = 0; c < numChannels; c++) {
      reader.readResidualExpGolombLikeParameter(chParams[c].param);
      reader.readExpGolombLike(chParams[c].c1, C1_EXPGOLOMBLIKE_PARAMETER);
      chParams[c].c1 = wrappingAdd16(chParams[c].c1, C1_BIAS);
      reader.readExpGolombLike(chParams[c].c2, C2_EXPGOLOMBLIKE_PARAMETER);
      chParams[c].c2 = wrappingAdd16(chParams[c].c2, C2_BIAS);
      if (c > 0) {
        reader.readExpGolombLike(chParams[c].d0, D0_EXPGOLOMBLIKE_PARAMETER);
        chParams[c].d0 = wrappingAdd16(chParams[c].d0, D0_BIAS);
      } else {
        chParams[c].d0 = 0;
      }
      if (reader.numBitsRead > inputNumBytes * 8) {
        return false;
      }
    }

    // Reconstruct warmup samples directly into output.
    for (size_t c = 0; c < numChannels; c++) {
      output[c] = dm2[c];
      output[numChannels + c] = wrappingAdd16(output[c], dm1[c]);
    }

    for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
      int16_t prevChDelta = 0;
      for (size_t c = 0; c < numChannels; c++) {
        int16_t res = 0;
        reader.readExpGolombLike(res, chParams[c].param);
        if (reader.numBitsRead > inputNumBytes * 8) {
          return false;
        }
        int16_t pred = (c == 0)
            ? predict(dm2[0], chParams[0].c2, dm1[0], chParams[0].c1)
            : predict(dm2[c], chParams[c].c2, dm1[c], chParams[c].c1, prevChDelta, chParams[c].d0);
        int16_t delta = wrappingAdd16(pred, res);
        output[i * numChannels + c] = wrappingAdd16(output[(i - 1) * numChannels + c], delta);
        dm2[c] = dm1[c];
        dm1[c] = delta;
        prevChDelta = delta;
      }
    }

    numSampleTuplesRead = numSampleTuples;
    numChannelsRead = numChannels;
    return true;
  }
};

class LPCompEncoder {
  std::vector<int16_t> deltas;
  std::vector<int16_t> residuals;
  std::vector<ChannelLPParams> chParams;

public:
  // Losslessly encode a block of numSampleTuples interleaved 16-bit multi-channel samples.
  // Channel 0 is predicted from its own 2 previous delta samples; each channel c >= 1 is
  // predicted from its own 2 previous delta samples and the current delta sample of channel c - 1.
  // Arguments:
  //   input = pointer to interleaved 16-bit data containing numSampleTuples * numChannels values
  //   numSampleTuples = number of sample tuples in this block (must fit in uint32_t)
  //   numChannels = number of channels per sample tuple (must fit in uint32_t)
  //   output = pointer to output buffer with capacity at least maxEncodedBytes(numSampleTuples, numChannels)
  //   numBitsWritten = optional pointer receiving exact number of bits written
  // Returns:
  //   number of bytes written to output.
  size_t encode(const int16_t *input, size_t numSampleTuples, size_t numChannels,
                uint8_t *output, size_t *numBitsWritten = nullptr) {
    BitStreamWriter writer(output);
    const size_t totalSamples = numSampleTuples * numChannels;
    const size_t rawNumBits = HEADER_NUM_BITS + totalSamples * 16;

    if (numChannels == 0 || numSampleTuples <= (size_t)NUM_LP_COEFS) {
      writer.write((uint32_t)numSampleTuples, 32);
      writer.write((uint32_t)numChannels, 32);
      writer.write(MODE_RAW, 1);
      for (size_t i = 0; i < totalSamples; i++) {
        writer.write((uint16_t)input[i], 16);
      }
      if (numBitsWritten != nullptr) {
        *numBitsWritten = writer.numBitsWritten;
      }
      return writer.numBytesWritten();
    }

    if (deltas.size() < totalSamples) {
      deltas.resize(totalSamples);
      residuals.resize(totalSamples);
    }
    if (chParams.size() < numChannels) {
      chParams.resize(numChannels);
    }

    // First-order delta transform, stored channel-major for contiguous per-channel access.
    for (size_t c = 0; c < numChannels; c++) {
      int16_t *d = &deltas[c * numSampleTuples];
      d[0] = input[c];
      for (size_t i = 1; i < numSampleTuples; i++) {
        d[i] = wrappingSub16(input[i * numChannels + c], input[(i - 1) * numChannels + c]);
      }
    }

    const size_t limit = numSampleTuples - (size_t)NUM_LP_COEFS;
    size_t lpNumBits = HEADER_NUM_BITS;
    int64_t prev22 = 0;

    for (size_t c = 0; c < numChannels; c++) {
      const int16_t *d = &deltas[c * numSampleTuples];
      int16_t *res = &residuals[c * numSampleTuples];

      lpNumBits += (size_t)valueToExpGolombLikeNumBits16(d[0], 14);
      lpNumBits += (size_t)valueToExpGolombLikeNumBits16(d[1], 14);

      if (c == 0) {
        int64_t x0x0 = 0, x0x1 = 0, x0x2 = 0;
        for (size_t j = 0; j < limit; j++) {
          int64_t xj0 = d[j];
          int64_t xj1 = d[j + 1];
          int64_t xj2 = d[j + 2];
          x0x0 += xj0 * xj0;
          x0x1 += xj0 * xj1;
          x0x2 += xj0 * xj2;
        }
        int64_t x1x1 = x0x0 - (int64_t)d[0] * d[0] + (int64_t)d[limit] * d[limit];
        int64_t x2x2 = x1x1 - (int64_t)d[1] * d[1] + (int64_t)d[limit + 1] * d[limit + 1];
        int64_t x1x2 = x0x1 - (int64_t)d[0] * d[1] + (int64_t)d[limit] * d[limit + 1];
        prev22 = x2x2;

        double xDivisor = (double)x0x0 * (double)x1x1 - (double)x0x1 * (double)x0x1;
        double c1f = 0.0, c2f = 0.0;
        if (xDivisor != 0.0) {
          double inv = 1.0 / xDivisor;
          c1f = ((double)x0x0 * (double)x1x2 - (double)x0x1 * (double)x0x2) * inv;
          c2f = ((double)x0x2 * (double)x1x1 - (double)x0x1 * (double)x1x2) * inv;
        }
        stabilize2ndOrderPredictor(c1f, c2f);
        chParams[0].c1 = quantizeCoef(c1f, C1_MIN + C1_BIAS, C1_MAX + C1_BIAS);
        chParams[0].c2 = quantizeCoef(c2f, C2_MIN + C2_BIAS, C2_MAX + C2_BIAS);
        chParams[0].d0 = 0;

        size_t bitDepthCounts[17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER] = {};
        for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
          res[i] = wrappingSub16(d[i], predict(d[i - 2], chParams[0].c2, d[i - 1], chParams[0].c1));
          bitDepthCounts[bitDepth16(res[i], RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER) - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]++;
        }
        size_t resBits = 0;
        chParams[0].param = bestExpGolombLikeParameter16(bitDepthCounts, resBits, limit);
        lpNumBits += (size_t)residualExpGolombLikeParameterEncodingNumBits[chParams[0].param - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]
                   + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(chParams[0].c1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER)
                   + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(chParams[0].c2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER)
                   + resBits;
      } else {
        const int16_t *p = &deltas[(c - 1) * numSampleTuples];
        int64_t y0y0 = 0, y0y1 = 0, y0y2 = 0;
        int64_t p2y2 = 0, y1p2 = 0, y0p2 = 0;
        for (size_t j = 0; j < limit; j++) {
          int64_t yj0 = d[j];
          int64_t yj1 = d[j + 1];
          int64_t yj2 = d[j + 2];
          int64_t pj2 = p[j + 2];
          y0y0 += yj0 * yj0;
          y0y1 += yj0 * yj1;
          y0y2 += yj0 * yj2;
          p2y2 += pj2 * yj2;
          y1p2 += yj1 * pj2;
          y0p2 += yj0 * pj2;
        }
        int64_t y1y1 = y0y0 - (int64_t)d[0] * d[0] + (int64_t)d[limit] * d[limit];
        int64_t y2y2 = y1y1 - (int64_t)d[1] * d[1] + (int64_t)d[limit + 1] * d[limit + 1];
        int64_t y1y2 = y0y1 - (int64_t)d[0] * d[1] + (int64_t)d[limit] * d[limit + 1];
        int64_t p2p2 = prev22;
        prev22 = y2y2;

        double yDivisor = 2.0 * (double)y0y1 * (double)y0p2 * (double)y1p2
                        - (double)y0y1 * (double)y0y1 * (double)p2p2
                        + (double)y0y0 * (double)y1y1 * (double)p2p2
                        - (double)y0y0 * (double)y1p2 * (double)y1p2
                        - (double)y0p2 * (double)y0p2 * (double)y1y1;
        double c1f = 0.0, c2f = 0.0, d0f = 0.0;
        if (yDivisor != 0.0) {
          double inv = 1.0 / yDivisor;
          c1f = ((double)y0y0 * (double)y1y2 * (double)p2p2
               - (double)y0y0 * (double)y1p2 * (double)p2y2
               - (double)y0y1 * (double)y0y2 * (double)p2p2
               + (double)y0y1 * (double)y0p2 * (double)p2y2
               + (double)y0y2 * (double)y0p2 * (double)y1p2
               - (double)y0p2 * (double)y0p2 * (double)y1y2) * inv;
          c2f = ((double)y0y2 * (double)y1y1 * (double)p2p2
               - (double)y0y2 * (double)y1p2 * (double)y1p2
               - (double)y0y1 * (double)y1y2 * (double)p2p2
               + (double)y0y1 * (double)y1p2 * (double)p2y2
               - (double)y0p2 * (double)y1y1 * (double)p2y2
               + (double)y0p2 * (double)y1y2 * (double)y1p2) * inv;
          d0f = ((double)y0y0 * (double)y1y1 * (double)p2y2
               - (double)y0y0 * (double)y1y2 * (double)y1p2
               - (double)y0y1 * (double)y0y1 * (double)p2y2
               + (double)y0y1 * (double)y0y2 * (double)y1p2
               + (double)y0y1 * (double)y0p2 * (double)y1y2
               - (double)y0y2 * (double)y0p2 * (double)y1y1) * inv;
        }
        stabilize2ndOrderPredictor(c1f, c2f);
        chParams[c].c1 = quantizeCoef(c1f, C1_MIN + C1_BIAS, C1_MAX + C1_BIAS);
        chParams[c].c2 = quantizeCoef(c2f, C2_MIN + C2_BIAS, C2_MAX + C2_BIAS);
        chParams[c].d0 = quantizeCoef(d0f, D0_MIN + D0_BIAS, D0_MAX + D0_BIAS);

        size_t bitDepthCounts[17 - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER] = {};
        for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
          res[i] = wrappingSub16(d[i], predict(d[i - 2], chParams[c].c2, d[i - 1], chParams[c].c1, p[i], chParams[c].d0));
          bitDepthCounts[bitDepth16(res[i], RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER) - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]++;
        }
        size_t resBits = 0;
        chParams[c].param = bestExpGolombLikeParameter16(bitDepthCounts, resBits, limit);
        lpNumBits += (size_t)residualExpGolombLikeParameterEncodingNumBits[chParams[c].param - RESIDUAL_EXPGOLOMBLIKE_MIN_PARAMETER]
                   + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(chParams[c].c1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER)
                   + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(chParams[c].c2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER)
                   + (size_t)valueToExpGolombLikeNumBits16(wrappingSub16(chParams[c].d0, D0_BIAS), D0_EXPGOLOMBLIKE_PARAMETER)
                   + resBits;
      }
    }

    writer.write((uint32_t)numSampleTuples, 32);
    writer.write((uint32_t)numChannels, 32);

    if (lpNumBits <= rawNumBits) {
      writer.write(MODE_LP, 1);
      for (size_t c = 0; c < numChannels; c++) {
        writer.writeExpGolombLike(deltas[c * numSampleTuples + 0], 14);
        writer.writeExpGolombLike(deltas[c * numSampleTuples + 1], 14);
      }
      for (size_t c = 0; c < numChannels; c++) {
        writer.writeResidualExpGolombLikeParameter(chParams[c].param);
        writer.writeExpGolombLike(wrappingSub16(chParams[c].c1, C1_BIAS), C1_EXPGOLOMBLIKE_PARAMETER);
        writer.writeExpGolombLike(wrappingSub16(chParams[c].c2, C2_BIAS), C2_EXPGOLOMBLIKE_PARAMETER);
        if (c > 0) {
          writer.writeExpGolombLike(wrappingSub16(chParams[c].d0, D0_BIAS), D0_EXPGOLOMBLIKE_PARAMETER);
        }
      }
      for (size_t i = NUM_LP_COEFS; i < numSampleTuples; i++) {
        for (size_t c = 0; c < numChannels; c++) {
          writer.writeExpGolombLike(residuals[c * numSampleTuples + i], chParams[c].param);
        }
      }
    } else {
      writer.write(MODE_RAW, 1);
      for (size_t i = 0; i < totalSamples; i++) {
        writer.write((uint16_t)input[i], 16);
      }
    }

    if (numBitsWritten != nullptr) {
      *numBitsWritten = writer.numBitsWritten;
    }
    return writer.numBytesWritten();
  }
};

} // namespace lpcomp
