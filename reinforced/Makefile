BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: reinforced check lint test example clean

reinforced:
	@mkdir -p build
	cd src && "$(BLOOD)" build reinforced.main --opt 2 -o ../build/reinforced

check:
	cd src && "$(BLOOD)" check

lint:
	cd src && "$(BLOOD)" lint

test: reinforced
	python3 -I -m unittest discover -s tests -v

example: reinforced
	./build/reinforced examples/cycle.txt

clean:
	rm -rf build __pycache__ tests/__pycache__
