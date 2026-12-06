#!/bin/sh
set -eu
mkdir -p /workspace/submission
cat > /workspace/submission/revised.md <<'SCIREAD_GOLD'
During early life, animals develop from a single fertilized egg cell to hundreds, millions or even trillions of cells. These cells specialize to do different tasks; forming different tissues and organs like muscle, skin, lungs and liver. For more than a century, scientists have strived to understand the details of how animal cells become different and specialize, and have created many new techniques and technologies to help them achieve this goal.

Limbs – such as arms, legs and wings – form from small lumps of cells called limb buds. Scientists use the shrimp-like crustacean, Parhyale hawaiensis, to study development, including limb growth. This species is useful because it is easy to grow, manipulate and observe its developing young in the laboratory. Understanding how its limbs develop offers important new insights into how limbs develop in other animals too. Wolff, Tinevez, Pietzsch et al. have now combined advanced microscopy with custom computer software, called Massive Multi-view Tracker (MaMuT) to investigate this.

As limbs develop in Parhyale, the MaMuT software tracks how cells behave, and how they are organized. This analysis revealed that for cells to produce a limb bud, they need to split at an early stage into separate groups. These groups are organized along two body axes, one that goes from head to tail, and one that runs from back to belly. The limb grows perpendicular to these main body axes, along a new ‘proximal-distal’ axis that goes from nearest to furthest from the body. Wolff et al. found that the cells that contribute to the extremities of the limb divide faster than the ones that stay closer to the body. Finally, the results show that when cells in a limb divide, they mostly divide along the proximal-distal axis, producing one cell that is further from the body than the other. These cell activities may help limbs to get longer as they grow.

Notably, the groups of cells seen by Wolff et al. were expressing genes that had previously been identified in developing limbs. This helps to validate the new results and to identify which active genes control the behaviors of the analyzed cells.

These findings reveal new ways to study animal development. This approach could have many research uses and may help to link the mechanisms of cell biology to their effects. It could also contribute to new understanding of developmental and genetic conditions that affect human health.
SCIREAD_GOLD
