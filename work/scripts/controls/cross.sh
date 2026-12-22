#!/bin/bash
# Repeat the exact same timing control on the long-interval source.
set -euo pipefail
route=$1; name=$2
sed -e 's/branch =~ ^(A|B)/branch =~ ^(A|B|long)/' work/scripts/controls/timing.sh | bash -s -- hold "$route" long "$name"
