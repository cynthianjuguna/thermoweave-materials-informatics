# Independent research and reviewer exercises

These experiments are proposals. Keep them separate from the shipped baseline and explain the contribution you personally make.

## 1. Model a thermal boundary resistance

Assign an interfacial resistance only when the two phase labels differ. Derive the face law using two half-cell resistances and the added resistance. Include the physical cell width in the scaling. A periodic two-layer laminate has two interfaces per period. Derive the normal resistance of that period and use it as an analytical test. Check the zero-resistance limit and the response as resistance increases. Explain which existing mixture bounds require revision.

## 2. Determine whether the surrogate has learned grid scale

Recompute the descriptors on the subdivided validation maps. Replace lags measured in cells by lags corresponding to the same physical length. Re-evaluate both models under grouped splits. Report changes from descriptor scaling separately from changes in the finite-volume target. Explain why random splitting of directional rows would leak geometry.

## 3. Quantify sampling uncertainty

Generate at least 16 new independent seed groups. Preserve the paired organization of phase fraction, contrast and morphology. Compare paired t intervals with a bootstrap over complete seed groups. Report the sensitivity of the selected design to removing the most favorable and least favorable seeds. Avoid interpreting the minimum over eight samples as a guaranteed lower bound.

## 4. Predict a full tensor

Implement a covariance-aware surrogate that transforms consistently under axis permutations and yields positive eigenvalues. Evaluate off-diagonal components on fresh tilted volumes. Compare against a diagonal-only baseline. Before fitting, test the target transformation under a 90-degree rotation.

## 5. Reproduce a review cycle

Maintain a small review log with a source version, hypothesis, exact command, expected invariant, initial evidence, revision and rerun. A defensible contribution includes at least one failed check and its explanation when one occurs. Do not invent failures or claim validation on experimental specimens without measurements.
