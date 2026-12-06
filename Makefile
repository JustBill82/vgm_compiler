CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fopenmp -Wall
EXT_CXXFLAGS := -O3 -std=c++20 -shared -fPIC -fvisibility=hidden -Wall

VGM_DIR := tools/vgm
BINS := $(VGM_DIR)/vgm_forge $(VGM_DIR)/las_to_tsdf $(VGM_DIR)/ray_tsdf
GDEXT := $(VGM_DIR)/libvgm2_native.so

.PHONY: all bins gdext test clean

all: bins gdext

bins: $(BINS)

gdext: $(GDEXT)

$(VGM_DIR)/vgm_forge: $(VGM_DIR)/vgm_forge.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(VGM_DIR)/las_to_tsdf: $(VGM_DIR)/las_to_tsdf.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(VGM_DIR)/ray_tsdf: $(VGM_DIR)/ray_tsdf.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(VGM_DIR)/libvgm2_native.so: $(VGM_DIR)/vgm2_godot_ext.cpp $(VGM_DIR)/gdextension_interface.h
	$(CXX) $(EXT_CXXFLAGS) $(VGM_DIR)/vgm2_godot_ext.cpp -o $@

test: all
	python3 tools/test_vgm_engine.py

clean:
	rm -f $(BINS) $(GDEXT)
