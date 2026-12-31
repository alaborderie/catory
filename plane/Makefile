BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: plane check unit test example clean

plane:
	@mkdir -p build
	cd src && "$(BLOOD)" build plane.main --opt 2 -o ../build/plane

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

unit:
	cd src && "$(BLOOD)" test plane_strain_tests.blood && "$(BLOOD)" test axisymmetric_tests.blood && "$(BLOOD)" test plastic_tests.blood && "$(BLOOD)" test mazars_tests.blood && "$(BLOOD)" test at2_tests.blood && "$(BLOOD)" test at2_solve_tests.blood && "$(BLOOD)" test at2_coupled_tests.blood && "$(BLOOD)" test at2_split_tests.blood && "$(BLOOD)" test at2_spectral_tests.blood

test: plane unit
	python3 -m unittest discover -s tests -v

example: plane
	./build/plane examples/cantilever.txt

clean:
	rm -rf build
