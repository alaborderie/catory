BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: all build dynamics check test example example-free clean

all: build

build: dynamics

dynamics:
	@mkdir -p build
	cd src && "$(BLOOD)" build dynamics.main --opt 2 -o ../build/dynamics

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: dynamics
	python3 -I -m unittest discover -s tests -v

example: dynamics
	./build/dynamics examples/bar_forced.txt

example-free: dynamics
	./build/dynamics examples/bar_free.txt

clean:
	rm -rf build
