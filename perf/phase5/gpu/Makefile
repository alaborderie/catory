BLOOD ?= $(HOME)/.local/bin/blood
GLSLC ?= glslc

.PHONY: all reference shader check clean

all: reference shader

reference:
	@mkdir -p build
	cd src && "$(BLOOD)" build p5operator.main --opt 2 -o ../build/reference

shader:
	@mkdir -p build
	"$(GLSLC)" --target-env=vulkan1.1 -O -fshader-stage=compute \
		-o build/operator.spv shader/operator.comp

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

clean:
	rm -rf build
