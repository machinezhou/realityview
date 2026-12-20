#!/bin/bash
# A controlled pair with identical view synthesis, plus optional new occlusion.
set -euo pipefail
route=$1
variant=$2
[[ $route == straight || $route == turn ]]
[[ $variant == single || $variant == pair ]]
export NIGHT_RUN=night_${variant}
base=runs/${NIGHT_RUN}_$route
src=runs/night01_$route
mkdir "$base"
for dir in joint wide motion; do ln -s "../night01_$route/$dir" "$base/$dir"; done
if [[ $route == turn ]]; then ln -s ../night01_turn/depth "$base/depth"; fi
# Prepared from camera-only inputs. Only the frozen manifest is needed
# by the replay adapter, no other reconstruction outputs are exposed.
mkdir "$base/refine"
cp "$src/refine/frozen.json" "$base/refine/parent.json"
export NIGHT_BRANCH=$variant
bash work/scripts/space/night.sh "$route" legacy
if [[ $variant == pair ]]; then bash work/scripts/space/night.sh "$route" scene; fi
