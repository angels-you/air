#!/usr/bin/env bash
# index.sh: pushes the images of the model services to Docker Hub one at a
# time through cmd/services/<name>.sh and shows the progress: what is on
# Docker Hub already, what is being built, what is left. An image that is
# on Docker Hub under this version is skipped, so a stopped or failed run
# is continued by the same command. A failed service does not stop the
# others.
#   cmd/services/index.sh <version> [name...]    push (default: all thirteen)
#   cmd/services/index.sh status <version>       only the table, nothing is built
#   FORCE=1 cmd/services/index.sh 1.0.0 clap     build and push again what is there
#   NO_LATEST=1    only the version tag, latest stays
#   GPU=1          the GPU builds (<version>-gpu) of clap, demucs, whisper,
#                  allinone, mert, muq, panns, songformer; the other five have none and are left out
#   PUSH_TRIES=3   tries of one build
# The build output of each service goes to a log file (the path is printed).
# The images redistribute third party model weights: check their licences
# before pushing to a public repository (LICENSES.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
. cmd/services/lib.sh

USAGE="usage: cmd/services/index.sh [status] <version> [name...]"
# the arguments in any order: status, the names of services, the version
# (a leading "push" is accepted and means nothing)
ONLY_STATUS=""
V=""
PICK=()
for a in "$@"; do
  if [ "$a" = status ]; then ONLY_STATUS=1
  elif [ "$a" = push ]; then :
  elif known "$a"; then PICK+=("$a")
  elif [ -z "$V" ]; then V=${a#v}
  else echo "no service $a (${ALL[*]})"; exit 1
  fi
done
if [ -z "$V" ]; then echo "$USAGE"; exit 1; fi
if [ "$V" = dev ]; then echo "$USAGE   (dev is the local tag)"; exit 1; fi

# the services of this run
NAMES=()
for n in ${PICK[@]+"${PICK[@]}"} ; do NAMES+=("$n"); done
[ "${#NAMES[@]}" -gt 0 ] || NAMES=("${ALL[@]}")
if [ -n "${GPU:-}" ]; then
  KEEP=()
  for n in "${NAMES[@]}"; do if gpu "$n"; then KEEP+=("$n"); fi; done
  NAMES=(${KEEP[@]+"${KEEP[@]}"})
fi
[ "${#NAMES[@]}" -gt 0 ] || { echo "nothing to push"; exit 1; }
TOTAL=${#NAMES[@]}

if [ -n "$ONLY_STATUS" ]; then need_docker; else need_push; fi

LOGS=${LOGS:-${TMPDIR:-/tmp}/air-push-$V}
mkdir -p "$LOGS"

# state of each service: pushed, missing, skipped, failed
STATE=()

# clock: seconds as 1h02m03s
clock() {
  local t=$1
  if [ "$t" -ge 3600 ]; then printf '%dh%02dm%02ds' $((t / 3600)) $((t % 3600 / 60)) $((t % 60))
  elif [ "$t" -ge 60 ]; then printf '%dm%02ds' $((t / 60)) $((t % 60))
  else printf '%ds' "$t"; fi
}

# table: every service with its state
table() {
  local i done=0
  echo
  for i in "${!NAMES[@]}"; do
    case "${STATE[$i]}" in
      pushed)  printf '  [x] %-11s %s\n' "${NAMES[$i]}" "$(image "${NAMES[$i]}" "$V")"; done=$((done + 1)) ;;
      skipped) printf '  [x] %-11s %s (was there)\n' "${NAMES[$i]}" "$(image "${NAMES[$i]}" "$V")"; done=$((done + 1)) ;;
      failed)  printf '  [!] %-11s failed: %s\n' "${NAMES[$i]}" "$LOGS/${NAMES[$i]}.log" ;;
      *)       printf '  [ ] %-11s not on Docker Hub\n' "${NAMES[$i]}" ;;
    esac
  done
  echo "  on Docker Hub: $done of $TOTAL"
  echo
}

# what is on Docker Hub now
echo "checking Docker Hub for version $V ..."
for i in "${!NAMES[@]}"; do
  if pushed "${NAMES[$i]}" "$V"; then STATE[$i]=skipped; else STATE[$i]=missing; fi
done
table
[ -z "$ONLY_STATUS" ] || exit 0

# Ctrl+C stops the running build too
PID=""
trap '[ -n "$PID" ] && kill "$PID" 2>/dev/null; echo; echo "stopped: run the same command to continue"; exit 130' INT TERM

FAILED=0
for i in "${!NAMES[@]}"; do
  n=${NAMES[$i]}
  at="[$((i + 1))/$TOTAL]"
  if [ "${STATE[$i]}" = skipped ] && [ -z "${FORCE:-}" ]; then
    printf '%s %-11s on Docker Hub already, skipped\n' "$at" "$n"
    continue
  fi
  log="$LOGS/$n.log"
  printf '%s %-11s building and pushing, log: %s\n' "$at" "$n" "$log"
  start=$(date +%s)
  "cmd/services/$n.sh" "$V" >"$log" 2>&1 &
  PID=$!
  # a live line on a terminal: the time and the last line of the build
  while kill -0 "$PID" 2>/dev/null; do
    if [ -t 1 ]; then
      last=$(tail -n 1 "$log" 2>/dev/null | tr -d '\r' | cut -c1-70 || true)
      printf '\r\033[K    %s  %s' "$(clock $(($(date +%s) - start)))" "$last"
    fi
    sleep 2
  done
  [ -t 1 ] && printf '\r\033[K'
  took=$(clock $(($(date +%s) - start)))
  if wait "$PID"; then
    STATE[$i]=pushed
    printf '%s %-11s pushed in %s\n' "$at" "$n" "$took"
  else
    STATE[$i]=failed
    FAILED=$((FAILED + 1))
    printf '%s %-11s FAILED after %s, the end of the log:\n' "$at" "$n" "$took"
    tail -n 15 "$log" | sed 's/^/    /'
  fi
  PID=""
done

table
if [ "$FAILED" -gt 0 ]; then
  echo "$FAILED failed: run the same command to try them again"
  exit 1
fi
echo "all $TOTAL are on Docker Hub"
