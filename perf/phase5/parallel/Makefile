BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: all parallel profile reference check check-profile check-reference clean

all: parallel profile reference

parallel:
	@mkdir -p build/gen/src build/profile/gen/src
	python3 -I gen_parallel.py --tail src/parallel_tail.blood --namespace p5parallel \
		--usage 'usage: p5parallel <witness|stencil> NY MAX_ITERATIONS' \
		--out build/gen/src/main.blood
	cp src/package.blood build/gen/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/gen/workspace.blood
	cd build/gen && "$(BLOOD)" build p5parallel.main --opt 2 -o ../parallel

profile:
	@mkdir -p build/profile/gen/src
	python3 -I gen_parallel.py --tail src/profile_tail.blood --namespace p5profile \
		--usage 'usage: p5profile NY MAX_ITERATIONS' \
		--out build/profile/gen/src/main.blood
	printf 'Package {\n    name: "p5profile"\n    version: "0.1.0"\n    entry: "p5profile.main"\n}\n' \
		> build/profile/gen/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/profile/gen/workspace.blood
	cd build/profile/gen && "$(BLOOD)" build p5profile.main --opt 2 -o ../profile

reference:
	@mkdir -p build/reference/src
	python3 -I gen_parallel.py --scale-reference --out build/reference/src/main.blood
	cp reference/scale/src/package.blood build/reference/src/package.blood
	printf 'Workspace { members: ["src"] }\n' > build/reference/workspace.blood
	cd build/reference && "$(BLOOD)" build p5scale.main --opt 2 -o ../scale-ref

check:
	python3 -I gen_parallel.py --tail src/parallel_tail.blood --namespace p5parallel \
		--usage 'usage: p5parallel <witness|stencil> NY MAX_ITERATIONS' \
		--out build/gen/src/main.blood
	cd build/gen && "$(BLOOD)" check && "$(BLOOD)" lint

check-profile:
	python3 -I gen_parallel.py --tail src/profile_tail.blood --namespace p5profile \
		--usage 'usage: p5profile NY MAX_ITERATIONS' \
		--out build/profile/gen/src/main.blood
	cd build/profile/gen && "$(BLOOD)" check && "$(BLOOD)" lint

check-reference:
	python3 -I gen_parallel.py --scale-reference --out build/reference/src/main.blood
	cd build/reference && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
