BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: bar check clean

bar:
	@mkdir -p build
	cd src && $(BLOOD) build bar.main --opt 2 -o ../build/bar

check:
	cd src && $(BLOOD) check && $(BLOOD) lint

clean:
	rm -rf build
