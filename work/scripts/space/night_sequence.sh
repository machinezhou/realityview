#!/bin/bash
# Non-destructive replay in a fresh checkout with the frozen source assets.
# Afford adequate disk headroom before starting. Never overwrite an existing run.
set -euo pipefail
src=work/scripts/space
unset NIGHT_RUN NIGHT_BRANCH NIGHT_PRODUCT
for dir in runs/night01 runs/night{01,_pair,_single}_{straight,turn}; do
  if [[ -e $dir ]]; then echo "Output exists: $dir"; exit 1; fi
done
mkdir runs/night01
job() { bash "$src/night.sh" "$@"; }
review() { bash "$src/night_eval.sh" "$@"; }
for route in straight turn; do
    job "$route" oracle
    job "$route" control
    job "$route" checked
    job "$route" front_reference
    job "$route" extent_reference
    job "$route" lateral_reference
    review "$route" oracle
    review "$route" control
    review "$route" checked
done
job turn depth
for route in straight turn; do
    for task in motion joint wide refine score legacy scene; do job "$route" "$task"; done
    for variant in single pair; do bash "$src/night_replay.sh" "$route" "$variant"; done
    NIGHT_RUN=night_pair job "$route" final
    NIGHT_RUN=night_pair job "$route" clean
    NIGHT_RUN=night_pair job "$route" front
    NIGHT_RUN=night_pair job "$route" extent
    NIGHT_RUN=night_pair job "$route" lateral
    job "$route" measure
    review "$route" product
    review "$route" screen
    review "$route" release
    review "$route" result
done
cp "$src/night_player.html" runs/night01/index.html
bash "$src/night_finish.sh"
.conda/envs/g3_train/bin/python -B work/scripts/space/night_example.py
