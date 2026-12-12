# Part 3 — Multivalued belief propagation compared with the paper

The primary reference is [Guo, Nabokov and Johansson, sections 3.4.1-3.4.3](https://www.usenix.org/system/files/usenixsecurity26-guo-qian.pdf#page=9). The [discrete experiment](../ldpc/discrete_experiment.py) generates noisy bits about groups of ternary variables. Each factor passes a vector over the possible states of its recipient.

## How Part 3 differs from the paper

Guo, Nabokov and Johansson use belief propagation (BP) within a larger [adaptive experiment](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9). Part 3 asks a narrower question. **Given a fixed sequence of noisy observations, how accurately does BP estimate each hidden variable and its probability distribution?**

The central difference is how observations are chosen. In the paper, current beliefs influence which information is collected next. In our benchmark, the entire sequence of predicates is drawn before inference. As a result, we can compare noise levels on the same underlying data, but we cannot measure the benefit of adaptive selection.

| Component | Paper | Part 3 |
|---|---|---|
| Hidden variables and priors | Secret coefficients with scheme-specific distributions (§§2.1, 3.1) | Configurable finite domains. The benchmark uses eight ternary variables with prior $(0.2,0.5,0.3)$. |
| Observation model | A binary predicate with independent flip probability $1-\rho$ (§3.1) | Same conditional noise law applied to synthetic Boolean tables. |
| Initial evidence | Structured seven-bit encodings and a maximum-likelihood initialization (§§3.4.1, 3.4.3) | Seven random predicates per group. Bayesian marginalization uses the known priors. |
| Later observations | Adaptive selection based on current beliefs (Algorithm 2, lines 16–24) | Predetermined groups and predicates. No entropy-based skipping. |
| Decoder | SCA-LDPC framework cited as reference [16] in §3.4.2 | Independently implemented discrete sum-product BP in log space. |
| Output | Updated marginal probability mass functions (PMFs) using accumulated evidence (Algorithm 2, line 25) | One PMF per variable after each batch, retaining all earlier observations. |
| Evaluation | Incorrect coefficient estimates and recovery success (Figure 4) | Incorrect synthetic estimates, marginal error against enumeration, entropy, convergence, time and memory. |

### What the four Part 3 tasks establish

- **LDPC codes and Tanner graphs.** The [discrete factor graph](../ldpc/factor_graph.py) uses a Tanner-style bipartite structure. Each edge associates a variable with one axis of a likelihood table. The first two disjoint factors form a forest. Later groups link variables and introduce cycles. These likelihood tables allow more general constraints than even parity.
- **BP on synthetic data.** The [decoder](../ldpc/discrete_bp.py) updates beliefs incrementally. Algorithm 2 does not specify the internal equations, scheduling, message reuse or stopping rule. Our implementation uses [Kschischang, Frey and Loeliger, Eqs. (5)–(6)](https://www.mit.edu/~6.454/www_fall_2002/lizhong/factorgraph.pdf#page=5), synchronous updates, cached messages and a limit of 50 rounds by default.
- **Probabilistic inference.** The [experiment](../ldpc/discrete_experiment.py) compares BP marginals with enumeration of all 6,561 assignments at every checkpoint. Agreement tests the synthetic posterior. It cannot establish that the authors used identical decoder internals.
- **Convergence and error tolerance.** The [audit](part3-audit.md) separates stable messages, correct decisions and agreement with exact marginals. At 95% observation accuracy after 30 synthetic bits, BP decisions were 96.75% correct, exact marginal decisions were 99.625% correct and 91% of BP updates converged.

### Summary for the project report

We implemented and evaluated discrete belief propagation on synthetic observations using the noise model described by Guo, Nabokov and Johansson. The module supports configurable priors, multi-valued variables and incremental inference. We checked posterior marginals against exhaustive enumeration on small graphs and measured convergence, error tolerance and computational scaling. The experiment excludes cryptographic operations and adaptive observation selection. Its results describe synthetic inference and do not reproduce the paper’s ML-KEM recovery results.

## Methodology of the discrete experiment

See the [scientific audit](part3-audit.md) for graph checks, confidence intervals, scaling measurements and the convergence diagnosis.

The primary reference is the [USENIX prepublication PDF](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf). Section and algorithm numbers below refer to that version.

| Reference | What carries over | Scope or difference |
|---|---|---|
| [§3.1, Lemma 1](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=6) | Finite states, deterministic binary predicates, independent flips of probability $1-\rho$ | The experiment draws ternary variables from a synthetic prior. The decoder knows the generating accuracy. Predicates are random and need not be balanced. |
| [§3.4.1](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=8) and [Figure 3](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9) | Fixed multi-bit information on disjoint groups, then links between groups | We draw independent fair entries in each Boolean table. The first seven bits per group share one factor. There is no full-rotation construction or candidate search. |
| [§3.4.3](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9) and [Algorithm 2, line 15](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=10) | Compute initial marginal PMFs | The authors describe maximum likelihood without specifying the full conversion to marginal PMFs there. We explicitly weight group likelihoods by the generating priors and sum over other states. This Bayesian initialization is an approximation to that stage. |
| Algorithm 2, lines 16–24 | Random partitions of four variables per group and one noisy bit per group per batch | We draw the entire design before inference. We omit the low-entropy skip and adaptive choice. A partition can repeat an earlier group. The fixed design isolates the effect of noise but cannot measure gains from adaptivity. |
| [§3.4.2](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9) and Algorithm 2, lines 25–27 | Recompute beliefs using all observations and estimate individual values | The cited decoder is described by its role. Dense factors, synchronous rounds, cached messages, the convergence test and marginal modes are local decisions. We choose the lowest index within $10^{-12}$ of the largest probability to handle floating-point ties consistently. |
| [§3.4.3](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9) and [Figure 4, left panels](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=10) | Mean number of incorrect estimates against cumulative observations, 100 trials, including $\rho=0.95$ | Our unit is one synthetic bit. The other four accuracies, eight variables, eight linking batches, seed and extra diagnostics are experimental choices. There is no comparison with the key recovery curves in the right panels. |

Sections 3.2–3.3, the adaptive strategy, post-processing, the high-noise procedure in §3.5 and the practical experiment in §4 are outside this module. The entropy in Algorithm 2 line 19 is used for selection. It does not specify a BP termination test. Section 3.5 discusses logs for repeated noisy observations. Our use of log arithmetic throughout BP is a separate numerical decision.

### Scientific checks

1. **Noise model.** The [information test](../tests/ldpc/test_discrete_experiment.py) computes $H(S)-\sum_y P(y)H(S\mid Y=y)$ from the two BP posteriors. For biased and balanced predicates at all five accuracies it checks Lemma 1's $H_2(r)-H_2(\rho)$, where $r=(1-\rho)+(2\rho-1)P(f(S)=1)$. A second test sums a multi-bit likelihood over every possible output. Noise draws are independent given the state. Bits derived from the same hidden values can be dependent before conditioning.
2. **Message updates.** The [forest tests](../tests/ldpc/test_discrete_bp.py) enumerate assignments on separately generated graphs with mixed domain sizes and compare every marginal after additions, starting both with cached messages and from scratch. Other tests cover opposing soft evidence, impossible hard evidence, vanishingly small weights, an oscillating cycle and a converged but inaccurate cycle.
3. **Approximation error.** Every trial also scores each full assignment directly from the raw bits, multiplying by $\rho$ for agreement and $1-\rho$ for disagreement, and renormalizing after each bit. This reference bypasses factor construction and BP. It is feasible only because the benchmark is tiny. Each variable contributes $\frac12\sum_x |p_{\rm BP}(x)-p_{\rm exact}(x)|$ to the mean total variation distance. A zero distance means agreement with the model's posterior. The true state can still be uncertain.
4. **Evaluation.** A trial uses the same hidden states, tables, partitions and noise draws at each accuracy. Comparisons are paired, and successive checkpoints share evidence. The 5,000 rows represent 100 independent trials, five accuracies and ten checkpoints. Tables include the prior-only checkpoint. Plots start at the first observations. Bit counts are cumulative, with two initial factors representing 14 bits. BP runtime excludes data generation, enumeration and plotting.

The [benchmark](../examples/discrete_benchmark.py) writes `results/discrete/summary.csv`. This table reports the empirical flip rate separately from the specified probability of a correct bit. Accuracy is one minus mean Hamming distance divided by eight. Mean entropy is the average of $-\sum_x p_i(x)\log_2 p_i(x)$ over variables and trials, with zero terms omitted. This measures marginal uncertainty and does not account for joint dependence. Convergence, runtime and rounds include every trial, even when BP exhausts its budget. The next batch starts with the latest messages in either case.
