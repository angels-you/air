.PHONY: up down logs models test smoke
up:
	docker compose up -d --build
down:
	docker compose down
logs:
	docker compose logs -f essentia
models:
	docker compose run --rm download
test:
	go test ./...
	python -m pytest tests -q
smoke:
	python tests/smoke.py
