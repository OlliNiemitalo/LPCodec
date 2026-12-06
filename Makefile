CXX := g++
CXXFLAGS := -std=c++11 -O3 -Wall -Wextra -Isrc

.PHONY: all test clean

all: unittest liblpcodec-encoder.o liblpcodec-decoder.o

unittest: test/unittest.cpp liblpcodec-encoder.o liblpcodec-decoder.o src/lpcodec-core.hpp src/liblpcodec-encoder.h src/liblpcodec-decoder.h
	$(CXX) $(CXXFLAGS) -o unittest test/unittest.cpp liblpcodec-encoder.o liblpcodec-decoder.o -lm

liblpcodec-encoder.o: src/liblpcodec-encoder.cpp src/liblpcodec-encoder.h src/lpcodec-core.hpp
	$(CXX) $(CXXFLAGS) -c -o liblpcodec-encoder.o src/liblpcodec-encoder.cpp

liblpcodec-decoder.o: src/liblpcodec-decoder.cpp src/liblpcodec-decoder.h src/lpcodec-core.hpp
	$(CXX) $(CXXFLAGS) -c -o liblpcodec-decoder.o src/liblpcodec-decoder.cpp

test: unittest
	./unittest

clean:
	-rm -f unittest liblpcodec-encoder.o liblpcodec-decoder.o
