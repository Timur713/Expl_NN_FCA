PY ?= .venv/bin/python
export OPENBLAS_NUM_THREADS = 3
export OMP_NUM_THREADS = 3
export VECLIB_MAXIMUM_THREADS = 3
export MPLCONFIGDIR = .mpl-cache

.PHONY: data train evaluate figures notebook check reproduce unpack pack

data:
	$(PY) -m src.download
train:
	$(PY) -m src.train
evaluate:
	$(PY) -m src.evaluate
	$(PY) -m src.local
	$(PY) -m src.rules_extra
figures:
	$(PY) -m src.figures
notebook:
	$(PY) -m src.notebook
check: unpack
	$(PY) -m pytest -q
unpack:
	$(PY) -m src.artifacts unpack
pack:
	$(PY) -m src.artifacts pack
reproduce:
	$(MAKE) data
	$(MAKE) train
	$(MAKE) evaluate
	$(MAKE) figures
	$(PY) -m pytest -q
