.PHONY: up down logs test smoke
up:
	docker compose up --build -d
down:
	docker compose down
logs:
	docker compose logs -f panns
test:
	go test ./...
	python -m unittest discover -s tests
smoke:
	curl -fsS http://127.0.0.1:8096/readyz
