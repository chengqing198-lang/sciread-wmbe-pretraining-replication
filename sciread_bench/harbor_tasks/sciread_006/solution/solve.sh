#!/bin/sh
set -eu
mkdir -p /workspace/submission
cat > /workspace/submission/revised.md <<'SCIREAD_GOLD'
Ostriches are large flightless birds that lay the largest eggs of any animal and are also the heaviest living birds. They can run up to 43.5 mph making them the fastest birds on land. Ostriches are farmed in various parts of the world for their leather and large feathers. Ostriches belong to the Struthio genus and are part of the flightless bird group that includes emus, rheas, cassowaries, and kiwis. There are two living ostrich species: the common ostrich of sub-Saharan Africa and the Somali ostrich native to the Horn of Africa.
SCIREAD_GOLD
