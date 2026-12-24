_default:
	@just --list --unsorted --list-heading '' --list-prefix '— '

# Compile the given program and execute with the given args
exec program *args:
	#!/usr/bin/env bash
	set -euo pipefail

	compiler_flags=$(echo "{{args}}" | sed 's/ -- .*//; s/ --//')
	program_args=$(echo "{{args}}" | sed -n 's/.* -- //p')

	cargo run -q -- {{program}} $compiler_flags
	.cache/kaleic/binary.elf $program_args

serve-docs *args:
	mdbook serve docs {{args}}
