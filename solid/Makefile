BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: solid check test example clean

solid:
	@mkdir -p build
	cd src && "$(BLOOD)" build solid.main --opt 2 -o ../build/solid

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: solid
	python3 -m unittest discover -s tests -v

example: solid
	./build/solid examples/block.txt

clean:
	rm -rf build
