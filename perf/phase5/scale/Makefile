BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: scale check clean

scale:
	@mkdir -p build/gen/src
	python3 -I gen_scale.py --out build/gen/src/main.blood
	cp src/package.blood build/gen/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/gen/workspace.blood
	cd build/gen && "$(BLOOD)" build p5scale.main --opt 2 -o ../scale

check:
	@mkdir -p build/gen/src
	python3 -I gen_scale.py --out build/gen/src/main.blood
	cp src/package.blood build/gen/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/gen/workspace.blood
	cd build/gen && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
