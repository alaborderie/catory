BLOOD ?= $(HOME)/.local/bin/blood

.PHONY: contact check test example examples clean

contact:
	@mkdir -p build
	cd src && "$(BLOOD)" build contact.main --opt 2 -o ../build/contact

check:
	cd src && "$(BLOOD)" check && "$(BLOOD)" lint

test: contact
	python3 -I -m unittest discover -s tests -v

example: contact
	./build/contact examples/closure_cycle.txt

examples: contact
	./build/contact examples/closure_cycle.txt > /dev/null
	./build/contact examples/two_contacts.txt > /dev/null
	./build/contact examples/heterogeneous_cycle.txt > /dev/null

clean:
	rm -rf build
