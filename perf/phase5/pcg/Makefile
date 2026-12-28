BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: pcg check clean

pcg:
	@mkdir -p build
	cd src && "$(BLOOD)" build p5pcg.main --opt 2 -o ../build/pcg

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
