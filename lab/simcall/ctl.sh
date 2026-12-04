#!/bin/bash
# Start/stop the sim-call lab service on the Pi. Stop kills the whole process group (lab server, its
# resident whisper and piper), so nothing is left spinning. Start refuses if lab speech processes exist.
#   ctl.sh start CODE_DIR [PORT] | ctl.sh stop | ctl.sh status
D=/var/tmp/lab/simcall
case "$1" in
start)
  if ps -eo ni,args | awk '$1==19' | grep -qE "piper/piper|whisper-daemon"; then echo "lab speech processes still running; run stop first"; exit 1; fi
  cd $D && PYTHONPATH=/var/tmp/lab/pydeps PYTHONDONTWRITEBYTECODE=1 nohup /var/tmp/llm/guard.sh \
    /opt/pi-receptionist/app/.venv/bin/python simcall.py --code "$2" --port "${3:-8097}" > simcall.out 2>&1 < /dev/null &
  for i in $(seq 150); do grep -q "ready\|Error\|GUARD" $D/simcall.out 2>/dev/null && break; sleep 1; done
  tail -1 $D/simcall.out ;;
stop)
  for pid in $(pgrep -f "^/opt/pi-receptionist/app/.venv/bin/python simcall.py"); do
    pg=$(ps -o pgid= -p "$pid" | tr -d " "); [ -n "$pg" ] && kill -- -"$pg" 2>/dev/null
  done
  sleep 2
  # Lab-priority leftovers: resident speech processes and spawned lab servers (multiprocessing children
  # outlive a killed parent). The live service runs at nice -10/0, never 19.
  for p in $(ps -eo pid,ni,args | awk '$2==19 && (/piper\/piper/ || /whisper-daemon/ || /pi-receptionist\/app\/.venv\/bin\/python -B -c from multiprocessing/) {print $1}'); do kill "$p"; done
  ps -eo ni,pcpu,args | awk '$1==19' | grep -E "simcall|piper|whisper" || echo "stopped, nothing left" ;;
status)
  ps -eo pid,ni,pcpu,etime,args | grep -E "simcall|piper|whisper" | grep -v grep | cut -c1-120; cat /proc/loadavg ;;
esac
