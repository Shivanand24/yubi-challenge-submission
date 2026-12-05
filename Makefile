.PHONY: run test bench serve docker-build docker-run clean

IMAGE_NAME ?= yubi-voice-verifier

run:
	uv run --frozen python -m src.cli run-demo

test:
	uv run --frozen pytest -v

bench:
	uv run --frozen python -m src.cli benchmark --calls 1000 --out artifacts/benchmark_report.json

scale-sweep:
	uv run --frozen python -m src.cli scale-sweep --volumes 500,1000,2000,5000 --workers 1,2,4,8 --out artifacts/scale_sweep.json

serve:
	uv run --frozen python -m src.cli serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm $(IMAGE_NAME)

clean:
	rm -rf .pytest_cache .hypothesis artifacts/*.json *.db*
