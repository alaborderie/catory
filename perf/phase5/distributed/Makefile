BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: all build reference check clean

all: build

build:
	@mkdir -p build
	cd src && "$(BLOOD)" build p5dist.main --opt 2 -o ../build/p5dist

reference:
	@$(MAKE) -C reference operator
	@mkdir -p build
	cp reference/build/operator build/operator-reference

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint
	cd reference/src && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
	rm -rf reference/build
