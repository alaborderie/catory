BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: plastic check test test-chain example example-chain clean

plastic:
	@mkdir -p build
	cd src && "$(BLOOD)" build plastic.main --opt 2 -o ../build/plastic

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: plastic
	python3 -I -m unittest discover -s tests -v

test-chain: plastic
	python3 -I -m unittest discover -s tests -p 'test_chain.py' -v

example: plastic
	./build/plastic examples/cycle.txt

example-chain: plastic
	./build/plastic chain examples/chain_cycle.txt

clean:
	rm -rf build
