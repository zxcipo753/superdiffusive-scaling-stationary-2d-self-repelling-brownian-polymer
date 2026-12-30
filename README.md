# $t\sqrt{\log t}$ and $t(\log t)^{2/3}$ superdiffusion for the stationary two-dimensional self-repelling Brownian polymer and the lattice true self-avoiding walk

Peiwei Wu and Qian Peng  
December 28, 2026

Qian Peng is the sole corresponding author. Contact [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au).

[Revised source](main.tex) · [Finite checks](verify.py) · [Citation](CITATION.cff)

**Version note.** The [23-page PDF](main.pdf) preserves the first release of December 28, 2026, with Theorems 1–4 in their original form. The revised manuscript in `main.tex` strengthens these results and adds Theorem 5. This revision has no separate release number or matching PDF.

## Results

Each process starts at the origin in the specified stationary Gaussian environment. Variances average over the initial field and the noise. The orders hold at every sufficiently large deterministic time.

| Model | Fixed positive coupling |
| --- | --- |
| Isotropic planar polymer, I (Theorem 1) | Variance of order $t\sqrt{\log t}$ uniformly over unit directions. The spectral density need not be radial. |
| Polymer forced along one axis, N (Theorems 2 and 4) | Forced variance $2\nu a\,t(\log t)^{2/3}+O(t(\log t)^{1/3})$. The transverse variance is $2\nu t$. The two rescaled coordinates converge jointly to independent Brownian motions. |
| Lattice true self-avoiding walk, J (Theorem 3) | Variance of order $t\sqrt{\log t}$ uniformly over unit directions, with stationary free-field differences and unit local-time update. The rate class includes $w(s)=c+s_+$ for every $c\ge0$. |

In J the rate is continuous and nonnegative, $w(s)-w(-s)=s$, and $\int_{\mathbb R}w(s)e^{-s^2+a_0\log^2(2+|s|)}\,ds<\infty$ for some $a_0>0$. The proof allows zero rates and needs no second moment of the rate.

For I and N we write $V(x)=\int e^{ip\cdot x}m(p)\,d^2p$ with $m$ even, nonnegative and Dini continuous at zero with limit $m_0>0$. We require finite mass and a finite moment of order $2+\delta$ for some $\delta>0$. Set $a=(3\pi m_0\gamma^2/(2\nu^2))^{2/3}$. In N, dividing the forced and transverse coordinates by $\sqrt T(\log T)^{1/3}$ and $\sqrt T$, respectively, gives limiting variance rates $2\nu a$ and $2\nu$. The conditional path laws given the initial field converge weakly in probability on every fixed finite interval.

## Drift and noise

Theorem 5 holds $0<\gamma_T\le\Gamma$ constant during each run. Set $g=\gamma_T/\nu$ and define

$$
D_T=\begin{cases}
(1+\pi m_0 g^2\log T)^{1/2}&\text{in I},\\
(1+\tfrac32\pi m_0 g^2\log T)^{2/3}&\text{in N}.
\end{cases}
$$

In every unit direction in the forced space, the integrated drift has variance $2\nu T[D_T-1+O(g^2D_T^\alpha)]$, with $\alpha=1$ in I and $\alpha=1/2$ in N. For $\gamma_T\to0$ in I, or for any such bounded positive coupling in N, the error is $o(D_T-1)$. Divide the integrated drift by $\sqrt{2\nu T(D_T-1)}$ and the driving Brownian motion by $\sqrt T$. Their joint conditional path law approaches that of independent standard Brownian motions in mean squared Wasserstein distance for the uniform norm. This includes $\gamma_T^2\log T\to0$.

Corollary 1 gives almost-sure convergence of these conditional laws along each prescribed sequence satisfying its summability condition. For example, in N one may take $T_n=\exp(n^p)$ for $p>3$. In either model $p>1$ suffices when $\gamma_T^2\log T$ is bounded.

Section 12 compares the weak-coupling coefficients under the unit-mass convention and gives a distance bound at small fixed coupling in I. Fixed-coupling variance equivalents and path limits in I and J, almost-sure conditional limits along all times, and flat initial profiles lie outside these results.

## Reading the proof

Sections 2–3 derive both resolvent inequalities from the two parities of one trial. A detour around a square controls the inverse conductance in J. Sections 4–7 reflect the two largest Fourier variables around minus half the preceding sum. In N an orthogonal projection enforces cancellation even on the forced axis. Section 8 uses stationary increments to recover deterministic-time bounds.

Sections 9–12 control both pairings of the corrector error and estimate the quadratic variation. Only the bracket calculation temporarily removes an interval of the smallest radii. Angular averaging works for every nonempty subset of slots left after a Wick contraction. The corrector equation retains every degree of the trial.

## Reproduce the checks

In this directory, with Python 3.9 or later, run

```sh
python3 -I -B verify.py
```

The program uses only the standard library. Leave assertions enabled. A successful run ends with `PASS` and exits with status 0. Failures of deliberately altered identities are negative controls.

| Selected checks | Counts |
| --- | --- |
| Gaussian insertion and adjoint | 2,800 deletions |
| Resolvent inequalities using the full inverse form | 18 rational systems, four trials each, 72 reversed-sign failures of the adjoint identity |
| Exchange at zero total frequency | 1,215 cases, 1,215 failures without the half shift |
| Projection and weighted derivative | 702 nondegenerate pairs |
| Square detours | 50,625 profiles |
| Two time integrations | 96 Taylor coefficients |
| Radial cutoffs with supplied parameters and $M=60$ | 640 inputs, 56 simultaneous transitions |
| Wick products and bracket geometry | 121 identities, 56,232 disk tests, 24 contractions |
| Full raising operator on twelve collinear modes | 1,820 multisets through degree four, 612 nonzero outputs outside the trial support, cancellation at all 41 nonempty zero totals |

The stationary algebra tests use exact arithmetic. Supplementary examples include floating-point diagnostics and consistency checks of nine stored torus summaries without replaying individual paths. The analytic proof supplies all uniform estimates and stochastic limits.

## Source and integrity

The bibliography is included in `main.tex`. For a fresh PDF use pdfLaTeX in a separate build directory and repeat until the cross-references stabilize. The local manifest covers the original PDF and revised source as separate files. Check it here with `shasum -a 256 -c SHA256SUMS.txt`.

For the original version see the [first release](https://github.com/zxcipo753/superdiffusive-scaling-stationary-2d-self-repelling-brownian-polymer/releases/tag/v1.0.0) and [archived preprint](https://doi.org/10.5281/zenodo.25705145). The original source archive includes `.zenodo.json`. The corresponding release asset is named `default.zenodo.json`. The six-file Zenodo download omits that metadata file, which the original manifest also lists.

## Author contributions and AI disclosure

Peiwei Wu and Qian Peng conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
