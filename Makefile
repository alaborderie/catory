BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: bar check test tsan bench clean

bar:
	@mkdir -p build
	cd src && "$(BLOOD)" build bar.main --opt 2 -o ../build/bar

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: bar
	python3 -m unittest discover -s tests -v

# Data race detector on the parallel path: fails on the first report.
tsan:
	@mkdir -p build
	cd src && "$(BLOOD)" build bar.main --opt 2 --tsan -o ../build/bar-tsan
	TSAN_OPTIONS=halt_on_error=1 BLOOD_THREADS=16 CATORY_THREADS=16 CATORY_PARALLEL_MIN=0 \
		./build/bar-tsan 2 1e-4 210e9 1000 200000 >/dev/null

bench: bar
	python3 -I perf/bench.py

clean:
	rm -rf build
