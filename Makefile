.PHONY: test demo bench fault-replay scope-replay serve

PYTHONPATH ?= src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m felt_dewater_align.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m felt_dewater_align.cli bench --items 1500 --batch-size 50

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m felt_dewater_align.cli fault-replay

scope-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m felt_dewater_align.cli scope-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m felt_dewater_align.cli serve --host 0.0.0.0 --port 8000
