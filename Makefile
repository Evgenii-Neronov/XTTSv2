.PHONY: setup test

setup:
	bash scripts/00_system_deps.sh
	bash scripts/10_venv.sh
	bash scripts/20_install_python_deps.sh

test:
	bash scripts/30_smoke_test.sh
