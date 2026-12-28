BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: operator check clean

operator:
	@mkdir -p build
	cd src && "$(BLOOD)" build p5operator.main --opt 2 -o ../build/operator

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
