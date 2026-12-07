CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -fopenmp -Wall
EXT_CXXFLAGS := -O3 -std=c++20 -ffp-contract=off -fno-math-errno -shared -fPIC -fvisibility=hidden -Wall -Wextra -Werror
RT_HEADLESS_CXXFLAGS := -O3 -march=native -std=c++20 -ffp-contract=off -fno-math-errno -Wall -Wextra -Werror

VGM_DIR := tools/vgm
VGM_RT_DIR := tools/vgm_rt
VGM_RT_INC := -I$(VGM_RT_DIR)/include
VGM_RT_HDRS := $(wildcard $(VGM_RT_DIR)/include/*.hpp)
VGM_RT_CORE_SRCS := \
	$(VGM_RT_DIR)/src/vgm_rt_collision.cpp \
	$(VGM_RT_DIR)/src/vgm_rt_spatial.cpp \
	$(VGM_RT_DIR)/src/vgm_rt_continuum.cpp \
	$(VGM_RT_DIR)/src/vgm_rt_canvas.cpp \
	$(VGM_RT_DIR)/src/vgm_rt_sim.cpp

BINS := $(VGM_DIR)/vgm_forge $(VGM_DIR)/las_to_tsdf $(VGM_DIR)/ray_tsdf
GDEXT := $(VGM_DIR)/libvgm2_native.so
RT_HEADLESS := bin/vgm_sim_headless
RT_CANVAS_CLI := bin/vgm_canvas_cli

.PHONY: all bins gdext vgm_rt test test_canvas test_engine clean

all: bins gdext vgm_rt

bins: $(BINS)

gdext: $(GDEXT)

vgm_rt: $(RT_HEADLESS) $(RT_CANVAS_CLI)

$(VGM_DIR)/vgm_forge: $(VGM_DIR)/vgm_forge.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(VGM_DIR)/las_to_tsdf: $(VGM_DIR)/las_to_tsdf.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(VGM_DIR)/ray_tsdf: $(VGM_DIR)/ray_tsdf.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(RT_HEADLESS): $(VGM_RT_CORE_SRCS) $(VGM_RT_DIR)/src/vgm_sim_headless.cpp $(VGM_RT_HDRS)
	@mkdir -p bin
	$(CXX) $(RT_HEADLESS_CXXFLAGS) $(VGM_RT_INC) $(VGM_RT_CORE_SRCS) $(VGM_RT_DIR)/src/vgm_sim_headless.cpp -o $@

$(RT_CANVAS_CLI): $(VGM_RT_DIR)/src/vgm_rt_collision.cpp $(VGM_RT_DIR)/src/vgm_rt_canvas.cpp $(VGM_RT_DIR)/src/vgm_canvas_cli.cpp $(VGM_RT_HDRS)
	@mkdir -p bin
	$(CXX) $(RT_HEADLESS_CXXFLAGS) $(VGM_RT_INC) $(VGM_RT_DIR)/src/vgm_rt_collision.cpp $(VGM_RT_DIR)/src/vgm_rt_canvas.cpp $(VGM_RT_DIR)/src/vgm_canvas_cli.cpp -o $@

$(VGM_DIR)/libvgm2_native.so: $(VGM_DIR)/vgm2_godot_ext.cpp $(VGM_DIR)/gdextension_interface.h $(VGM_RT_CORE_SRCS) $(VGM_RT_DIR)/src/vgm_godot_bridge.cpp $(VGM_RT_HDRS)
	$(CXX) $(EXT_CXXFLAGS) -DVGM_RT_ENABLE_BRIDGE $(VGM_RT_INC) \
		$(VGM_DIR)/vgm2_godot_ext.cpp \
		$(VGM_RT_CORE_SRCS) \
		$(VGM_RT_DIR)/src/vgm_godot_bridge.cpp \
		-o $@

test: all
	python3 tools/test_vgm_engine.py
	python3 tools/test_photo_sensor.py
	python3 tools/test_pixel_canvas.py

test_canvas: gdext vgm_rt
	python3 tools/test_pixel_canvas.py

test_engine: gdext vgm_rt
	python3 tools/vgm_rt/tests/test_vgm_rt.py

clean:
	rm -f $(BINS) $(GDEXT) $(RT_HEADLESS) $(RT_CANVAS_CLI)
