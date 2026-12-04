#!/usr/bin/env bash
# deploy.sh: deploys an image version to a server over ssh with docker run:
# copies the environment file, pulls the image, replaces the container and
# waits for its health check; an unhealthy start rolls back to the image
# that ran before.
#
#   DEPLOY_HOST=user@server cmd/deploy.sh [version]      default: latest
#
# Settings (environment):
#   DEPLOY_HOST      ssh target, required
#   DEPLOY_ENV       local env file sent to the server, default cmd/.env.prod
#                    (one file with every key: cp cmd/.env.example cmd/.env.prod; gitignored)
#   DEPLOY_DIR       folder on the server, default ~/air
#   DEPLOY_NAME      container name, default air
#   DEPLOY_NETWORK   docker network of nats on the server, default none
#   DEPLOY_TMPFS     size of the /tmp/reporter tmpfs, default 4g;
#                    (WORKERS x DOWNLOAD_MAX_SIZE x 3: original, derived files, stems).
#                    The local model services (services/) are deployed apart, with docker compose;
#                    air reaches them over the network (<NAME>_URL), no shared volume.
#   IMAGE            default angelsyou/air
set -euo pipefail
cd "$(dirname "$0")/.."

HOST=${DEPLOY_HOST:?set DEPLOY_HOST=user@server}
VERSION=${1:-latest}
IMAGE=${IMAGE:-angelsyou/air}
ENV_FILE=${DEPLOY_ENV:-cmd/.env.prod}
DIR=${DEPLOY_DIR:-air}
NAME=${DEPLOY_NAME:-air}
NETWORK=${DEPLOY_NETWORK:-}
TMPFS=${DEPLOY_TMPFS:-4g}

[ -f "$ENV_FILE" ] || { echo "deploy: $ENV_FILE not found (DEPLOY_ENV)"; exit 1; }

# the environment: only the owner reads it
echo "deploy: $IMAGE:$VERSION to $HOST as $NAME"
ssh "$HOST" "mkdir -p $DIR && chmod 700 $DIR"
scp -q "$ENV_FILE" "$HOST:$DIR/$NAME.env"
ssh "$HOST" "chmod 600 $DIR/$NAME.env"

# the switch on the server: the values go as arguments, never into the script
ssh "$HOST" bash -s -- "$IMAGE:$VERSION" "$NAME" "$DIR/$NAME.env" "$NETWORK" "$TMPFS" <<'REMOTE'
set -euo pipefail
IMAGE=$1 NAME=$2 ENV_FILE=$3 NETWORK=$4 TMPFS=$5

# the image that runs now: the rollback target
PREVIOUS=$(docker inspect -f '{{.Image}}' "$NAME" 2>/dev/null || true)

docker pull -q "$IMAGE"

# start replaces the container with image $1
start() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true

  args=(-d --name "$NAME" --restart unless-stopped
    --env-file "$ENV_FILE"
    --tmpfs "/tmp/reporter:rw,uid=10001,gid=10001,mode=0700,size=$TMPFS"
    --stop-timeout 75
    --log-opt max-size=50m --log-opt max-file=5)
  [ -n "$NETWORK" ] && args+=(--network "$NETWORK")

  docker run "${args[@]}" "$1" >/dev/null
}

# healthy waits for the docker health check, at most 90 seconds
healthy() {
  for _ in $(seq 1 45); do
    status=$(docker inspect -f '{{.State.Health.Status}}' "$NAME" 2>/dev/null || echo missing)
    case "$status" in
      healthy) return 0 ;;
      unhealthy|missing) return 1 ;;
    esac
    running=$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || echo false)
    [ "$running" = "true" ] || return 1
    sleep 2
  done
  return 1
}

# the running jobs finish (SIGTERM, then up to 75 s), then the new one starts
docker stop "$NAME" >/dev/null 2>&1 || true
start "$IMAGE"

if healthy; then
  echo "deploy: $NAME is healthy on $IMAGE"
  docker image prune -f >/dev/null 2>&1 || true
  exit 0
fi

echo "deploy: $NAME did not become healthy; last logs:"
docker logs --tail 50 "$NAME" 2>&1 || true

if [ -n "$PREVIOUS" ]; then
  echo "deploy: rolling back to $PREVIOUS"
  start "$PREVIOUS"
  healthy && echo "deploy: rollback is healthy" || echo "deploy: rollback is NOT healthy"
fi
exit 1
REMOTE
