#!/bin/bash
set -eu
[[ $# = 2 ]]
bash work/scripts/phase4/run.sh "$1" "$2" straight & first=$!
bash work/scripts/phase4/run.sh "$1" "$2" turn & second=$!
result=0
wait "$first" || result=1
wait "$second" || result=1
exit "$result"
