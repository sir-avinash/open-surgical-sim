#!/usr/bin/env bash
# Manage the background teleoperation studio server: start | stop | restart | status | logs.
# State lives in runs/studio/ (gitignored). Extra arguments after the command go to run_studio.py.
set -euo pipefail
cd "$(dirname "$0")/.."
STATE=runs/studio
PIDFILE="$STATE/server.pid"
LOG="$STATE/server.log"
PORT="${STUDIO_PORT:-7860}"
mkdir -p "$STATE"

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

start() {
    if running; then echo "already running (pid $(cat "$PIDFILE")) at http://localhost:$PORT"; return; fi
    if [[ "${STUDIO_WATCH:-1}" == "1" ]]; then
        # The supervisor owns the server and restarts it whenever the source changes.
        nohup setsid bash -c "exec \"\${SIM_PYTHON:-python3}\" scripts/studio_supervisor.py --port $PORT --log $LOG $*" > "$STATE/supervisor.log" 2>&1 < /dev/null &
    else
        nohup setsid bash scripts/run_studio.sh --port "$PORT" "$@" > "$LOG" 2>&1 < /dev/null &
    fi
    echo $! > "$PIDFILE"
    for _ in $(seq 1 120); do
        if curl -fsS -m 2 "http://${STUDIO_PROBE_HOST:-localhost}:$PORT/studio/status" > /dev/null 2>&1; then
            echo "started (pid $(cat "$PIDFILE")): http://localhost:$PORT"; return
        fi
        sleep 1
    done
    echo "server did not answer within 120 s; see $LOG" >&2; return 1
}

stop() {
    if running; then
        pid=$(cat "$PIDFILE")
        kill "$pid" 2>/dev/null || true
        for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep .5; done
        kill -9 "$pid" 2>/dev/null || true
        echo "stopped"
    else
        echo "not running"
    fi
    rm -f "$PIDFILE"
}

case "${1:-status}" in
    start) shift; start "$@" ;;
    stop) stop ;;
    restart) shift; stop; start "$@" ;;
    status)
        if running; then echo "running (pid $(cat "$PIDFILE")): http://localhost:$PORT"; curl -fsS -m 3 "http://localhost:$PORT/studio/status" || true; echo
        else echo "not running"; fi ;;
    logs) tail -n "${2:-60}" "$LOG" ;;
    *) echo "usage: $0 start|stop|restart|status|logs" >&2; exit 2 ;;
esac
