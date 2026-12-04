.PHONY: weights up gpu down logs test
weights:
	docker compose run --rm weights
up:
	docker compose up -d --build muq
gpu:
	docker compose -f compose.yaml -f compose.gpu.yaml up -d --build muq
down:
	docker compose down
logs:
	docker compose logs -f muq
test:
	go test ./... && python -m pytest -q tests
