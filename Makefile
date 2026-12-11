# AIR: common tasks. The Docker images go to Docker Hub (angelsyou/air,
# angelsyou/air-<model>) through cmd/push.sh and cmd/services.sh:
#   make push VERSION=1.0.0 && make push-models VERSION=1.0.0
# Settings: cmd/.env (cp cmd/.env.example cmd/.env), never in git.
VERSION ?= $(shell git describe --tags --exact-match 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo dev)
DEV = APP_ENV=development CONFIG_DIR=config PROMPTS_DIR=prompts SCHEMAS_DIR=schemas TEMP_DIR=$(CURDIR)/tmp/reporter

.PHONY: build test test-go vet run providers image image-models push push-models up down fmt proto

build:            ## the binary for this machine
	go build -trimpath -o air ./cmd/reporter

fmt:
	gofmt -w cmd internal models client services

proto:            ## the gRPC code in proto/ from proto/air.proto
	protoc --proto_path=proto --go_out=proto --go_opt=paths=source_relative --go-grpc_out=proto --go-grpc_opt=paths=source_relative air.proto

vet:
	go vet ./...

test-go:          ## Go tests with the race detector (ffmpeg, nats-server enable more)
	go test -race -count=1 ./...

test:             ## vet and Go tests
	cmd/test.sh

run: build        ## local run with the config, prompts and schemas of the repository; reads cmd/.env*
	$(DEV) NATS_URL=$${NATS_URL:-nats://127.0.0.1:4222} ./air

providers: build  ## the state of every provider
	$(DEV) ./air providers

image:
	cmd/build.sh $(VERSION)

image-models:     ## the images of the local model services (services/)
	VERSION=$(VERSION) cmd/services.sh build

push:             ## make push VERSION=1.0.0
	cmd/push.sh $(VERSION)

push-models:      ## make push-models VERSION=1.0.0
	cmd/services/index.sh $(VERSION)

up:
	docker compose up -d nats air

down:
	docker compose down
