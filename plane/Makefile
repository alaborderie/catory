BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: plane check test example clean

plane:
	@mkdir -p build
	cd src && "$(BLOOD)" build plane.main --opt 2 -o ../build/plane

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: plane
	python3 -m unittest discover -s tests -v

example: plane
	./build/plane examples/cantilever.txt

clean:
	rm -rf build
