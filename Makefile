# FPGA CNN accelerator — single entry point
PYTHON ?= .venv/bin/python
PIP    ?= .venv/bin/pip
IVERILOG ?= iverilog
VVP ?= vvp
VERILATOR ?= verilator
YOSYS ?= yosys

RTL := rtl/mac_pe.v rtl/systolic_array.v rtl/requant_relu.v rtl/sp_ram.v rtl/axi_lite_slave.v rtl/cnn_accel_top.v
RTL_ABS := $(abspath $(RTL))
EPOCHS ?= 5
RTL_IMAGES ?= 100
CPU_IMAGES ?= 1000

.PHONY: all venv data train export lint test sim synth results ci clean

all: results

.venv/bin/python:
	python3 -m venv .venv
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

venv: .venv/bin/python

data: venv
	$(PYTHON) -c "from python.mnist_io import download_mnist; download_mnist('data/mnist')"

train: venv data
	$(PYTHON) python/train_mnist.py --epochs $(EPOCHS) --seed 1

export: venv
	$(PYTHON) python/export_rtl_vectors.py --images $(RTL_IMAGES)

lint:
	$(VERILATOR) --lint-only -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSED -Wno-UNUSEDSIGNAL -Wno-WIDTH -Wno-SYNCASYNCNET --top-module cnn_accel_top $(RTL)

build/tb:
	mkdir -p build/tb

test: build/tb
	$(IVERILOG) -g2005 -o build/tb/tb_mac_pe.vvp rtl/mac_pe.v tb/tb_mac_pe.v && $(VVP) build/tb/tb_mac_pe.vvp | tee build/tb/tb_mac_pe.log
	grep -q '^PASS tb_mac_pe' build/tb/tb_mac_pe.log
	$(IVERILOG) -g2005 -o build/tb/tb_requant.vvp rtl/requant_relu.v tb/tb_requant_relu.v && $(VVP) build/tb/tb_requant.vvp | tee build/tb/tb_requant.log
	grep -q '^PASS tb_requant_relu' build/tb/tb_requant.log
	$(IVERILOG) -g2005 -o build/tb/tb_sa.vvp rtl/mac_pe.v rtl/systolic_array.v tb/tb_systolic_array.v && $(VVP) build/tb/tb_sa.vvp | tee build/tb/tb_sa.log
	grep -q '^PASS tb_systolic_array' build/tb/tb_sa.log
	$(IVERILOG) -g2005 -o build/tb/tb_ram.vvp rtl/sp_ram.v tb/tb_sp_ram.v && $(VVP) build/tb/tb_ram.vvp | tee build/tb/tb_ram.log
	grep -q '^PASS tb_sp_ram' build/tb/tb_ram.log
	$(IVERILOG) -g2005 -o build/tb/tb_axi.vvp $(RTL) tb/tb_axi_lite.v && $(VVP) build/tb/tb_axi.vvp | tee build/tb/tb_axi.log
	grep -q '^PASS tb_axi_lite' build/tb/tb_axi.log

build/verilator/sim_accel: $(RTL) sim/verilator_main.cpp
	mkdir -p build/verilator
	$(VERILATOR) -O2 -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSED -Wno-UNUSEDSIGNAL -Wno-WIDTH -Wno-SYNCASYNCNET --cc --exe --build -o sim_accel --Mdir $(abspath build/verilator) --top-module cnn_accel_top $(RTL_ABS) $(abspath sim/verilator_main.cpp)

sim: build/verilator/sim_accel train export
	$(PYTHON) python/run_rtl_eval.py --images $(RTL_IMAGES)

synth:
	bash scripts/synth_yosys.sh

results: lint test train
	$(PYTHON) python/eval_fp32.py
	$(PYTHON) python/eval_golden.py --images 10000
	$(PYTHON) python/cpu_reference.py --images $(CPU_IMAGES)
	$(MAKE) export RTL_IMAGES=$(RTL_IMAGES)
	$(MAKE) build/verilator/sim_accel
	$(PYTHON) python/run_rtl_eval.py --images $(RTL_IMAGES)
	$(MAKE) synth
	@echo "Wrote measured outputs under results/"

ci: lint test train
	$(PYTHON) python/eval_golden.py --images 200 --results results/golden_ci.txt
	$(MAKE) export RTL_IMAGES=8
	$(MAKE) build/verilator/sim_accel
	$(PYTHON) python/run_rtl_eval.py --images 8 --results results/rtl_ci.txt
	$(MAKE) synth

clean:
	rm -rf build obj_dir .venv
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
