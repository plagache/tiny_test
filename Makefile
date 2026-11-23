#------------------------------------------------#
#   VARIABLES                                    #
#------------------------------------------------#
PYTHON_VERSION	?= 3.12
VENV			?= .venv
REQUIREMENTS	?= requirements.txt

BIN   = ${VENV}/bin
PYTHON = ${BIN}/python
ACTIVATE = ${BIN}/activate

#------------------------------------------------#
#   SETUP                                        #
#------------------------------------------------#
setup: venv install

venv:
	uv venv --python ${PYTHON_VERSION} ${VENV}
	ln -sf ${ACTIVATE} activate

install: requirements

requirements: ${REQUIREMENTS}
	uv pip install -r ${REQUIREMENTS}

#------------------------------------------------#
#   INFO                                         #
#------------------------------------------------#
list:
	uv pip list

version:
	uv python list

size:
	du -hd 0
	du -hd 0 ${VENV}
	wc -l minimal.py examples/*

#------------------------------------------------#
#   RECIPES                                      #
#------------------------------------------------#
mini:
	uv run minimal.py

efficientnet:
	uv run examples/efficientnet.py

kernel:
	uv run examples/kernel.py

matrix:
	uv run examples/matrix.py

mlp:
	uv run examples/mlp.py

mnist:
	uv run examples/mnist.py

resnet:
	uv run examples/resnet.py

test:
	uv run examples/test.py

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache

fclean: clean
	rm -rf ${VENV}
	rm -rf activate

re: fclean setup mini

#------------------------------------------------#
#   SPEC                                         #
#------------------------------------------------#
.PHONY: setup venv install requirements list version size mini efficientnet kernel matrix mlp mnist resnet test clean fclean re
