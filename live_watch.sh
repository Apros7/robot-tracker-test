#!/bin/bash
# Keeps live.py running: started at login by ~/.config/autostart/live.desktop, so after a power-up the
# tracker comes back by itself. Runs the model chosen on the touchscreen (--model selected, i.e.
# selected_model.txt) on the Orbbec, with --exit-on-camera-loss so a camera that isn't there yet at boot,
# or drops out, makes live.py exit and get started again here. Output in live.log (previous run's in
# live.prev.log). A live.py already running (started by hand) is left alone; when it ends, this one takes
# over. kiosk.py ends live.py to switch models, and this starts it again with the new choice.
cd "$(dirname "$0")"
POLL_S=5

running() { pgrep -u "$USER" -f 'python[0-9.]* (-u )?live\.py' >/dev/null; }   # as kiosk.py's LIVE_PATTERN

while true; do
    if ! running; then
        [ -f live.log ] && mv live.log live.prev.log
        nice -n 5 .venv/bin/python -u live.py --source orbbec --model selected --host 0.0.0.0 --exit-on-camera-loss --max-fps 4.5 --stream-width 480 \
            >live.log 2>&1 </dev/null &
        echo "$(date '+%F %T') started live.py ($!) with $(cat selected_model.txt 2>/dev/null || echo the default model)"
        wait $!
        code=$?
        echo "$(date '+%F %T') live.py ended (exit $code)"
    fi
    sleep "$POLL_S"
done
