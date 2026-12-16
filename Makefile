CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -DNDEBUG -Wall -Wextra
all: bin/kmeans
bin/kmeans: src/kmeans.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@
# library baseline (needs OpenCV dev files: sudo apt-get install -y libopencv-dev pkg-config)
baseline: bin/cv_baseline
bin/cv_baseline: src/cv_baseline.cpp src/kmeans.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -Wno-unused-function $< -o $@ $$(pkg-config --cflags --libs opencv4)
test: bin/kmeans
	python3 tests/test_kmeans.py
clean:
	rm -rf bin
.PHONY: all baseline test clean
