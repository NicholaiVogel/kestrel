PYTHON ?= python

.PHONY: walk check hardware
walk:
	$(PYTHON) simulation/walk.py --save work/walk.npz

check:
	$(PYTHON) simulation/walk.py --check
	$(PYTHON) simulation/walk.py --model 225 --check
	$(PYTHON) experiments/check.py

hardware:
	$(PYTHON) hardware/sim/rig.py
	$(PYTHON) hardware/cad/plate.py
