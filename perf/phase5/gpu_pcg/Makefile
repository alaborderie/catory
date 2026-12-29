GLSLC ?= glslc
PYTHON ?= python3
SHADER_SRC := ../gpu/shader/operator.comp
SHADER_SPV := build/operator.spv

.PHONY: shader test-light clean

# Note: do NOT invoke flock inside this Makefile; the caller wraps heavy
# builds/runs with `flock /tmp/catory-heavy.lock ...` to avoid double-locking.
shader:
	@mkdir -p build
	"$(GLSLC)" --target-env=vulkan1.0 -O -fshader-stage=compute \
		-o "$(SHADER_SPV)" "$(SHADER_SRC)"

test-light:
	"$(PYTHON)" -I -m unittest discover -s . -v

clean:
	rm -rf build __pycache__
