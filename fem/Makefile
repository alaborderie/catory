BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: check unit binaries test bench

check:
	"$(BLOOD)" check && "$(BLOOD)" lint

unit:
	"$(BLOOD)" test direct.blood && "$(BLOOD)" test solve.blood

binaries:
	$(MAKE) -C ../plane plane
	$(MAKE) -C ../solid solid
	$(MAKE) -C ../thermal thermal

test: unit binaries
	python3 -m unittest discover -s tests -v

bench: binaries
	python3 -I bench_direct.py
