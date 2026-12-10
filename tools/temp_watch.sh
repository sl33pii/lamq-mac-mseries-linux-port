#!/bin/sh
# Log the hottest Tp0* sensor every few seconds while a command's pid lives: temp_watch.sh <pid> <log> [seconds]
while kill -0 "$1" 2>/dev/null; do
    echo "$(date +%T) $(sensors macsmc_hwmon-isa-0000 | awk '/Tp0/ { gsub(/[^0-9.]/, "", $4); if ($4 > m) m = $4 } END { print m }')" >> "$2"
    sleep "${3:-5}"
done
