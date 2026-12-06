#!/bin/sh
set -eu
mkdir -p /workspace/submission
cat > /workspace/submission/revised.md <<'SCIREAD_GOLD'
In 2006, the International Astronomical Union (IAU) reclassified Pluto, downgrading its planetary status. This decision was made during the IAU's 26th General Assembly in Prague, Czech Republic, highlighting the organization's pivotal role in defining celestial classifications.

Astronomers debated Pluto's status as the ninth planet in our solar system. However, the discovery of several objects in the Kuiper Belt, a region beyond Neptune, in the early 2000s sparked a reevaluation of what constitutes a planet, demonstrating the ever-evolving nature of scientific knowledge.

A working group was formed at the 2006 IAU meeting to develop a new definition for planets. After extensive discussion, they proposed a definition that introduced the category of "dwarf planets," which included Pluto and other similar objects. According to the new definition, a planet must orbit the sun, have enough mass to form a nearly round shape, and clear the neighborhood around its orbit. 
Pluto does not meet the third criterion because its orbit overlaps with other objects in the Kuiper Belt, meaning it hasn't cleared its orbital path. As a result, Pluto was reclassified as a dwarf planet, along with other bodies like Eris and Ceres.

The IAU officially adopted this new definition in 2006, and Pluto has been recognized as a dwarf planet ever since.
SCIREAD_GOLD
