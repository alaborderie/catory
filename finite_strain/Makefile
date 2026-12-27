BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: finite_strain check test example clean

finite_strain:
	@mkdir -p build
	cd src && "$(BLOOD)" build finite_strain.main --opt 2 -o ../build/finite_strain

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: finite_strain
	python3 -I -m unittest discover -s tests -v

example: finite_strain
	./build/finite_strain examples/traction_compression.txt

clean:
	rm -rf build
