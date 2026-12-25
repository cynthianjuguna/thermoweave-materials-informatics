PYTHON ?= python3
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
.PHONY: test quick data validation inference audit verify figures reproduce
test:
	$(PYTHON) -m unittest discover -s tests -v
quick:
	$(PYTHON) -m therm.study --quick
data:
	$(PYTHON) -m therm.study
validation:
	$(PYTHON) -m therm.validation
inference:
	$(PYTHON) -m therm.informatics
	$(PYTHON) -m therm.challenge
audit:
	$(PYTHON) -m therm.audit
verify:
	$(PYTHON) -m therm.audit --verify
figures:
	$(PYTHON) -m therm.plots
	$(PYTHON) -m therm.report
reproduce:
	$(MAKE) data
	$(MAKE) validation
	$(MAKE) inference
	$(MAKE) audit
	$(MAKE) figures
	$(MAKE) test
	$(MAKE) verify
