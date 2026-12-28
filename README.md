# $t\sqrt{\log t}$ and $t(\log t)^{2/3}$ superdiffusion for the stationary two-dimensional self-repelling Brownian polymer and the lattice true self-avoiding walk

Peiwei Wu and Qian Peng  
December 28, 2026

Qian Peng is the sole corresponding author. Contact [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au).

[Read the preprint](main.pdf) · [LaTeX source](main.tex) · [Standalone verifier](verify.py) · [Citation](CITATION.cff)

## Results and scope

Theorems 1–4 are self-contained annealed stationary results at fixed coupling. Expectations average over the prescribed Gaussian initial field and the independent driving noise. The variance orders hold at every sufficiently large deterministic time.

| Model | Result |
| --- | --- |
| Isotropic two-dimensional self-repelling Brownian polymer (Theorem 1) | Each coordinate variance has order $t\sqrt{\log t}$. |
| Anisotropic polymer forced along one axis (Theorems 2 and 4) | The forced variance is asymptotic to $2\nu a\,t(\log t)^{2/3}$. The transverse variance is $2\nu t$. The coordinates converge jointly after rescaling. |
| Lattice true self-avoiding walk with stationary free-field differences (Theorem 3) | Each coordinate variance has order $t\sqrt{\log t}$. The jump rate is one plus the positive part of the current height difference, with no upper cutoff. |

In the convention $V(x)=\int e^{ip\cdot x}m(p)\,d^2p$, set $m_0=m(0)$ and
$a=(3\pi m_0\gamma^2/(2\nu^2))^{2/3}$. For every finite $H>0$, Theorem 4 gives convergence in $C([0,H],\mathbb R^2)$,

$$
\left(\frac{X^1_{T\cdot}}{\sqrt T(\log T)^{1/3}},
      \frac{X^2_{T\cdot}}{\sqrt T}\right)
\Longrightarrow
\left(\sqrt{2\nu a}\,B^1,\sqrt{2\nu}\,B^2\right),
$$

where $B^1$ and $B^2$ are independent standard Brownian motions. The exact moment equivalent follows from a separate mean-square estimate.

Flat or zero-height initial data, quenched limits, and general universality remain open. Theorems 1 and 3 leave both the limiting variance coefficients and the functional limits open.

## Reading the proof

Sections 2–3 derive the two resolvent inequalities and pass from finite Gaussian fields to the stationary processes. Sections 4–7 center the last Fourier insertion at $-q/2$, where $q$ is the preceding sum. This makes the two insertions cancel at zero total frequency. Section 8 uses stationary increments to recover deterministic-time bounds.

For the joint limit, Sections 7.2 and 9.1 give the restricted dual estimate. Section 10.2 chooses a finite grid at each observation time. Section 11.2 removes the degree cutoff from the bracket after the time and frequency limits. The corrector equation uses every degree of the trial.

## Reproduce the checks

From the directory containing this folder, run

```sh
python3 -I -B deliverable/verify.py
```

The verifier uses Python 3.9 or later and only the standard library. It needs no network connection, sibling modules or external data files. Leave assertions enabled. A successful run ends with `PASS` and exit status 0. Reported failures of deliberately altered formulas are expected negative controls.

The parity check uses 18 distinct rational systems with four trials each (72 tests). It checks both inequalities in (5) by exact rational comparison. All 72 reversed-sign failures concern the adjoint identity. The two inequalities alone do not identify the sign.

| Selected finite checks | Counts |
| --- | --- |
| Gaussian insertion and adjoint identities | 2,800 deletions |
| Exchange at zero total frequency | 1,215 cases, 1,107 failures without the half shift |
| Radial and angular cutoff formulas | 640 supplied inputs, 12 simultaneous transitions |
| Hermite products and bracket geometry | 121 polynomial identities, 56,232 disk tests, 24 contractions |
| Full raising operator on twelve collinear modes | 1,820 multisets through degree four, 612 nonzero outputs outside the trial support, all 41 nonempty zero totals cancel |

The stationary checks use exact arithmetic with supplied radial values. The supplementary lattice examples include marked chains, crossings, records, and floating-point diagnostics. Nine embedded torus summaries are checked for internal consistency. The program does not replay individual trajectories. The uniform bounds, tightness and process limits require the analytic proof.

## Build and integrity

The bibliography is included in `main.tex`. To rebuild with pdfLaTeX from inside this folder, direct auxiliary files and the new PDF to a temporary directory.

```sh
build=$(mktemp -d)
for pass in 1 2 3; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$build" main.tex || exit 1
done
printf '%s\n' "$build/main.pdf"
```

To verify the distributed files, run `shasum -a 256 -c SHA256SUMS.txt` inside this folder. The manifest covers the six other files, including [the preprint metadata](.zenodo.json). A local rebuild may differ in timestamps and font versions.

## Author contributions and AI disclosure

Peiwei Wu and Qian Peng conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
