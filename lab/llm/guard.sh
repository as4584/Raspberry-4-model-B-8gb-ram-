#!/bin/bash
# Run a lab command only while no phone call is up; kill it the moment a call starts.
# Usage: guard.sh <cmd...>   (exit 99 = call active at start, 98 = killed for a call)
chans() { sudo -n asterisk -rx "core show channels count" 2>/dev/null | awk '/active channel/{print $1}'; }
[ "$(chans)" = "0" ] || { echo "GUARD: call active, not starting" >&2; exit 99; }
setsid nice -n 19 "$@" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  c="$(chans)"
  if [ -n "$c" ] && [ "$c" != "0" ]; then
    echo "GUARD: call started, killing lab job" >&2
    kill -9 -- -"$pid" 2>/dev/null; exit 98
  fi
  sleep 0.5
done
wait "$pid"
