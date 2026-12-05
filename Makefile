CXX := g++
CXXFLAGS := -std=c++11 -O3 -Wall -Wextra -Isrc

.PHONY: all test clean

all: unittest liblpcomp-encoder.o liblpcomp-decoder.o

unittest: test/unittest.cpp liblpcomp-encoder.o liblpcomp-decoder.o src/lpcomp-core.hpp src/liblpcomp-encoder.h src/liblpcomp-decoder.h
	$(CXX) $(CXXFLAGS) -o unittest test/unittest.cpp liblpcomp-encoder.o liblpcomp-decoder.o -lm

liblpcomp-encoder.o: src/liblpcomp-encoder.cpp src/liblpcomp-encoder.h src/lpcomp-core.hpp
	$(CXX) $(CXXFLAGS) -c -o liblpcomp-encoder.o src/liblpcomp-encoder.cpp

liblpcomp-decoder.o: src/liblpcomp-decoder.cpp src/liblpcomp-decoder.h src/lpcomp-core.hpp
	$(CXX) $(CXXFLAGS) -c -o liblpcomp-decoder.o src/liblpcomp-decoder.cpp

test: unittest
	./unittest

clean:
	-rm -f unittest liblpcomp-encoder.o liblpcomp-decoder.o
