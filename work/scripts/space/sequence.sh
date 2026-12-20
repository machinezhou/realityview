#!/bin/bash
set -euo pipefail
job() { bash work/scripts/space/launch.sh "$@"; }
case $1 in
  21)
    job export pack pack.py
    for a in native matched;do
      job "$a" reference synthetic.py "$a"
      job "static_$a" reference memory.py "$a" study 5
      job "evaluate_$a" eval assess.py "$a" study 5
    done;;
  22)
    job sync net estimate.py
    job range product synthetic.py visual
    job static3 study memory.py visual study 5
    job review3 eval assess.py visual study 5
    job errors eval errors.py
    job plane product ground.py
    job groundhist study memory.py ground study 5
    job groundreview eval assess.py ground study 5;;
  23)
    job static4 product memory.py visual product 5
    job review4 eval assess.py visual product 5
    job trajectory eval trajectory.py;;
  25)
    for window in 20 50;do
      job "static_$window" product memory.py visual product "$window"
      job "review_$window" eval assess.py visual product "$window"
    done;;
  26)
    job motion dynamic track.py product
    job motion_ref dynamic_ref track.py study
    job tracks eval movement.py;;
  delivery)
    job panels eval review.py
    job check eval check.py
    job seams eval seams.py
    source work/scripts/paired_env.sh
    python -B work/scripts/space/receipt.py;;
  *) exit 2;;
esac
