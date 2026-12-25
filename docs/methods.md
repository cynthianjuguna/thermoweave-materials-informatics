# Methods and assumptions

## 1. Domain and material model

Use cell-centered voxels with equal spacing and periodic boundary conditions. Let the indicator χ equal one in the conducting phase and zero elsewhere. The dimensionless conductivity is k = 1 + (r − 1)χ. The material in each phase is linear, isotropic and homogeneous. The model assumes perfect thermal contact, steady state, no internal sources and no radiation. It resolves diffusive conduction at a continuum scale. There is no phonon scattering model, electronic structure calculation or calibration to real specimens.

The canonical ensemble uses 32³ voxels. Each seed determines one normally distributed white-noise volume. A filter multiplies its Fourier coefficients by

$$\exp[-(s_x^2 q_x^2+s_y^2 q_y^2+s_z^2 q_z^2)/2].$$

The wave numbers q are angular frequencies in inverse voxels. Scale vectors are N/24 times (1,1,1), (2.6,1,1) and (1,2.6,2.6). Longer filtering along x favors elongated regions. Longer filtering along y and z favors sheets with an x normal. These labels describe a statistical tendency. They do not guarantee connected fibers or perfect layers.

Select the highest-ranked fraction of the filtered field. The chosen fractions are exactly representable on the grid. Increasing the fraction within one seed and family produces nested phase masks. Across families the underlying random input is shared. The random stream is determined by [721903,N,seed]. The design is 8 seeds × 3 families × 3 fractions × 2 contrasts. The 144 cases correspond to 72 distinct masks.

## 2. Discrete periodic cell problem

Use the negative temperature gradient as the driving field. In voxel units write temperature as minus the sum of a linear ramp and a periodic corrector. A positive unit drive in direction j gives a positive flux in a uniform medium. For each positive face connecting nodes a and b, two half-cell resistances in series yield

$$g_{ab}=2 k_a k_b/(k_a+k_b).$$

Let D take forward differences in x, y, z and B contain one uniform unit field for each loading direction. For each column solve

$$D^T G D u_j=-D^T G B_j,\qquad
q_j=G(B_j+D u_j),\qquad K_{ij}=\langle q_{j,i}\rangle.$$

G is diagonal on faces. The transpose Dᵀ sums incoming values minus outgoing values. The right-hand side has zero mean by periodicity. The mean of u is fixed to zero because adding a constant leaves flux unchanged. The macroscopic tensor is not symmetrized on output. This preserves the ability to detect violations of reciprocity.

A fixed-point check on sign convention is a perfect laminate. A load along its normal yields the harmonic series result. In-plane loads yield the arithmetic parallel result. The same two quantities bound directional effective conductivity for these two scalar phases.

## 3. Solver and preconditioning

The operator is an implicit nearest-neighbor stencil. Applying it costs O(M) for M cells. The preconditioner inverts the periodic constant-coefficient Laplacian with symbol

$$\lambda=4\sum_{i=1}^3 \sin^2(\pi m_i/N_i).$$

Set the inverse of the zero mode to zero. The FFT costs O(M log M). On the zero-mean subspace the stiffness quadratic form lies between the smallest and largest face conductivities times that of the reference operator. This explains why phase contrast can affect convergence. The code exits immediately when the forcing is zero. Otherwise the recurrence stops at relative residual 10⁻⁸, confirms the explicit residual and raises an error if 350 iterations are exhausted.

By summation by parts the stationary field satisfies

$$K_{ij}=\langle (B_i+D u_i)^T G(B_j+D u_j)\rangle.$$

Here the average divides the sum over all positive faces by the number of cells, not by three times that number. This supplies an independent energy identity and implies reciprocity. Positive material conductivities imply a positive definite homogenized tensor.

## 4. Sensitivity without solving a second cell problem

For a fixed geometry differentiate Kjj with respect to the phase contrast r. The term containing the derivative of u vanishes because the corrector minimizes the energy for its applied load. The remaining derivative is the weighted sum of squared face gradients. For one face,

$$\partial_r g_{ab}=2(k_b^2\chi_a+k_a^2\chi_b)/(k_a+k_b)^2.$$

The validation suite compares all three diagonal sensitivities with centered differences at r = 16 and step 0.001 on nine 12³ masks. This derivative is taken at fixed voxel labels. It does not describe changing the volume fraction.

## 5. Verification hierarchy

- Analytical laminate solutions on all axes at four contrasts.
- Independent sparse reference for four random 5 × 6 × 7 cells. It builds a graph incidence matrix explicitly, removes the first temperature degree of freedom and solves a sparse direct system. This changes the gauge and provides an independent stencil construction.
- Translation, axis permutation, global rescaling, monotonicity, nullspace and adjoint tests.
- Balance residual, energy mismatch and reciprocity error on all original loads. The production sweep rejects violations above 10⁻⁷.
- Refinement by subdividing the same 12³ phase map into 24³, 36³ and 48³ grids. Unlike regenerating noise at the new resolution, this holds the voxel geometry fixed. Report the Frobenius norm of the tensor change divided by the norm of the finer tensor.
- Reload the float32 archives and reconstruct their face fields. The tolerance for these checks is 3 × 10⁻⁶. It is intentionally looser than the original float64 solve.

## 6. Feature engineering and statistical units

Each row contains one diagonal response. Define p = volume fraction − 0.5 and c = log₄(r) − 1.5. The composition basis is p, c, p², pc and p²c. The image model adds seven directional descriptors, each entering as z, zc, zp and z². These include interface crossing, transverse crossing, normalized two-point covariance at 1, 3 and 6 cells, mean transverse three-cell covariance and fraction of uninterrupted all-conductor straight lines. Some are redundant by construction. Ridge regularization stabilizes this representation. Coefficients should not be read as causal effects.

Transform each observed Kjj into a fraction of the gap between the lower and upper mixture bounds. Clip to [10⁻⁸,1−10⁻⁸] and regress its logit. The inverse logistic map returns a bounded prediction. This constraint applies to the diagonal components only. It does not create a full admissible tensor model. The benchmark excludes uniform materials where the bounds coincide.

For each outer split, fit centering, scaling, intercept and ridge penalty within the training data. Choose the penalty from 0.01, 0.1, 1, 10 and 100 by inner seed-grouped validation minimizing MAE in physical response units. The held-seed test removes every related structure and direction from that seed. The held-family test asks a different question and permits shared latent random fields across training and test families. Neither experiment proves extrapolation to experimental micrographs.

The stress test uses new seed streams, widths 0.375 and 0.625, contrast 9 and a rotated smoothing direction in the xy plane. The wave-vector filter is symmetrized on Nyquist planes. At each of three angles, six random seeds and two fractions yield twelve volumes. Predictions are trained using only the original design. The independent challenge comprises 36 volumes and 108 scalar responses.

## 7. Uncertainty and screening

Compare an oriented structure with its isotropic counterpart at identical seed, contrast, loading direction and fraction. Compute the mean of eight signed differences. Add and subtract the 97.5th percentile of the Student t distribution with seven degrees of freedom times the standard error. These small-sample intervals are pointwise and assume approximately normal seed-level differences. No familywise error control is claimed. Percent changes divide the difference in means by the isotropic mean.

The design screen maximizes minimum observed Kxx across the eight seeds while minimizing conductor fraction and average flux concentration. Flux concentration is the spatial 99th percentile divided by the spatial mean of a vector magnitude formed from each cell's three outgoing face samples. This is a discrete indicator, not a collocated measurement or an inferred failure probability. A nondominated row has no competitor at least as good in all three objectives and strictly better on at least one.

## Related literature

- J. C. Michel, H. Moulinec and P. Suquet, [Effective properties of composite materials with periodic microstructure: a computational approach](https://doi.org/10.1016/S0045-7825(98)00227-8), 1999. Periodic homogenization and Fourier-based computation.
- [A new three-dimensional finite-volume model for evaluation of thermal conductivity of periodic multiphase composites](https://doi.org/10.1016/j.ijheatmasstransfer.2019.05.031), 2019. Context for periodic 3D finite-volume transport.

The code implements the discrete scheme derived above. The papers give context and do not supply the numerical datasets or validate these particular results.
