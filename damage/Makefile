BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: damage check test example clean

damage:
	@mkdir -p build
	cd src && "$(BLOOD)" build damage.main --opt 2 -o ../build/damage

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: damage
	python3 -I -m unittest discover -s tests -v

example: damage
	./build/damage examples/bar_damage_cycle.txt

clean:
	rm -rf build
