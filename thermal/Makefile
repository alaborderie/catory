BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: thermal check test example clean

thermal:
	@mkdir -p build
	cd src && "$(BLOOD)" build thermal.main --opt 2 -o ../build/thermal

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: thermal
	python3 -m unittest discover -s tests -v

example: thermal
	./build/thermal examples/plate.txt
	./build/thermal examples/bar.txt

clean:
	rm -rf build
