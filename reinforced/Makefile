BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: reinforced check lint unit test example example-bar example-mesh example-tie2d example-tie2d-mazars verify-tie2d clean

reinforced:
	@mkdir -p build
	cd src && "$(BLOOD)" build reinforced.main --opt 2 -o ../build/reinforced

check:
	cd src && "$(BLOOD)" check

lint:
	cd src && "$(BLOOD)" lint

unit:
	cd src && "$(BLOOD)" test coupled_tests.blood && "$(BLOOD)" test coupled_sparse_tests.blood

test: reinforced unit
	python3 -I -m unittest discover -s tests -v

example: reinforced
	./build/reinforced examples/cycle.txt

example-bar: reinforced
	./build/reinforced examples/bar_t3.txt

example-mesh: reinforced
	./build/reinforced examples/bar_mesh.txt

example-tie2d: reinforced
	./build/reinforced examples/tie2d_elastic_local.txt

example-tie2d-mazars: reinforced
	./build/reinforced examples/tie2d_mazars_local.txt

verify-tie2d: reinforced
	python3 -I validation/tie2d_coupled/check.py --binary build/reinforced

clean:
	rm -rf build __pycache__ tests/__pycache__
