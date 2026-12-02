#!/bin/bash
# Keeps kiosk.py on the touchscreen: started at login by ~/.config/autostart/kiosk.desktop.
# Waits until X reports a connected screen, then starts kiosk.py (output in kiosk.log, the previous
# run's in kiosk.prev.log). Starts it again if it exits, and restarts it when the screen comes back
# after being unplugged, because a window opened without a screen stays sized for X's 640x480 desktop.
# /sys/class/drm/*/status is not used: it said "disconnected" while xrandr showed DP-1 connected.
cd "$(dirname "$0")"
export DISPLAY=${DISPLAY:-:0}
POLL_S=3

connected() { xrandr --current 2>/dev/null | grep -q ' connected'; }

kiosk=
had_screen=no
while true; do
    if connected; then
        if [ "$had_screen" = no ] && [ -n "$kiosk" ] && kill -0 "$kiosk" 2>/dev/null; then
            kill "$kiosk"; wait "$kiosk" 2>/dev/null; kiosk=
        fi
        had_screen=yes
        if [ -z "$kiosk" ] || ! kill -0 "$kiosk" 2>/dev/null; then
            # One started by hand already runs: leave it alone.
            if ! pgrep -u "$USER" -f '^python3 kiosk.py' >/dev/null; then
                [ -f kiosk.log ] && mv kiosk.log kiosk.prev.log
                nice -n 10 python3 kiosk.py >kiosk.log 2>&1 </dev/null &
                kiosk=$!
                echo "$(date '+%F %T') started kiosk.py ($kiosk)"
            fi
        fi
    else
        had_screen=no
    fi
    sleep "$POLL_S"
done
