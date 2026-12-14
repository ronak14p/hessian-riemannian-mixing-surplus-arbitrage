# Hessian-Riemannian Mixing Surplus and Inter-Population Gyroscopic Arbitrage

**Exact Thresholds for Budget-Balanced Multi-Agent Learning**  
Ronak Patel, Avon Labs

[Read the preprint](Manuscript.pdf) or inspect the [LaTeX source](manuscript.tex).

The paper extends the mixing-surplus threshold for budget-balanced transfers (Patel 2026, doi:10.5281/zenodo.25201110) from single-population replicator dynamics to two settings: continuous-time follow-the-regularized-leader dynamics with arbitrary strictly convex regularizers, and several interacting populations.

1. Aggregate budget-balanced transfers split into skew-symmetric matrices and a lump-sum symmetric gauge, which never affects learning. With respect to the dual volume of the mirror map, the divergence of the learning field equals minus a mobility-weighted mixing surplus. Consequently no regularizer and no balanced transfer can make an interior equilibrium of a pure polymatrix game asymptotically stable.
2. A target is exponentially stabilizable exactly when the aggregate surplus is positive. An explicit lift attains the optimal abscissa with a finite transfer. Cross-population transfers can stabilize populations whose own surplus is negative. Population-wise balance forbids this arbitrage.
3. Varying the regularizer gives a strict three-tier hierarchy (Shannon, separable, general) for three or more strategies, with explicit witnesses. Tsallis regularizers show phase reversals at q = log2 3 and q = log2(3/2).
4. For two populations with two strategies, replicator orbits obey an exact variance equipartition. This fixes the sign of the first-return law at every amplitude. The heteroclinic stability index tends to minus the aggregate surplus over ab.
5. An averaged Lyapunov function gives semi-global basins. Under the Burg barrier, equipartition breaks at order E^2, and an unstable cycle bounds the basin.

## Reproduce the checks

From the directory containing these files, run

```sh
python3 verify_primary.py
```

The program needs only the standard library. It was run with Python 3.14 and uses no language features newer than Python 3.8. It finishes in a few seconds.

The expected result is 280 passes: 189 exact checks, 37 adversarial controls and 54 numerical diagnostics. The program stops at the first failure with a nonzero exit status. The reference output is in [primary.log](primary.log). An independent standard-library verification suite (`verify_independent.py`, 163 checks: 114 exact, 31 adversarial, 18 numerical; reference output in [independent.log](independent.log)) cross-checks all results via distinct algebraic and symplectic methods. The pseudo-random seed is fixed, so the output is deterministic on a given platform. Floating-point residuals may differ slightly between systems. The rational certificates cover finite instances, and the general results rely on the proofs.

To rebuild the paper using Tectonic 0.15.0 with its standard bundle, run

```sh
tectonic --keep-logs manuscript.tex
mv manuscript.pdf Manuscript.pdf
```

The release build used cached resources and an isolated system font configuration. On systems with incompatible Fontconfig rules, use a clean build environment. PDF timestamps may differ. Before rebuilding, verify the distributed files with

```sh
sha256sum -c SHA256SUMS.txt
```

[Deposit metadata](zenodo-metadata.json) describes the manuscript. The manuscript and figures are licensed under CC BY 4.0. The verification code and data are under the MIT License. See [LICENSE](LICENSE).
