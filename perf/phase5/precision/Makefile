BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: precision check clean

precision:
	@mkdir -p build/gen/src
	python3 -I gen_precision.py --out build/gen/src/main.blood
	cp src/package.blood build/gen/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/gen/workspace.blood
	cd build/gen && "$(BLOOD)" build p5prec.main --opt 2 -o ../precision

check:
	@mkdir -p build/gen/src
	python3 -I gen_precision.py --out build/gen/src/main.blood
	cp src/package.blood build/gen/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/gen/workspace.blood
	cd build/gen && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
