# Part 3 — LDPC and belief propagation compared with the paper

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

- **LDPC codes and Tanner graphs.** The [binary baseline](ldpc.md) retains exact even-parity checks. The [discrete graph](../ldpc/factor_graph.py) supports uncertain evidence through likelihood tables.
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

## How the binary baseline compares

| Task | Binary baseline | Paper |
|---|---|---|
| LDPC codes and Tanner graphs | Each variable node represents one bit. Each check node represents a known even-parity constraint. A fixed binary matrix defines the edges. | The unknowns are secret coefficients. Observations provide uncertain information about groups of coefficients. |
| BP on synthetic data | The decoder repeatedly exchanges messages on a fixed graph for one received word. | The study uses BP to refine estimates as more observations become available. |
| Probabilistic inference | Each bit has two possible values. The decoder returns a probability for each value. | Each coefficient can take several values. The authors report a probability distribution over those possibilities. |
| Convergence and error tolerance | Tests measure message stability, parity violations and decoding errors under independent bit flips. | The authors track incorrect coefficient estimates and recovery success as the number of oracle calls increases. |

The [paper’s discussion of inference and evaluation](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9) explains what the authors estimate. The corresponding repository components are the [Tanner graph](../ldpc/tanner_graph.py), [binary decoder](../ldpc/belief_propagation.py) and [experiment metrics](../ldpc/metrics.py).

## What a probability means in each model

In the binary decoder, a row of `result.probabilities` such as `[0.8, 0.2]` assigns an 80% probability to zero and a 20% probability to one. Since the two entries sum to one, a single log-likelihood ratio (LLR) captures the full distribution.

$$
L = \log\frac{P(X=0)}{P(X=1)} = \log\frac{0.8}{0.2} = \log 4.
$$

This pair is itself a probability mass function (PMF). **LLRs and PMFs are two ways to express probabilistic information.** The limitation here is the binary model. A distribution over more than two possible values generally needs more than one independent probability. A single binary LLR cannot describe how the remaining probability is divided among several alternatives.

The distinction also applies to the graph. In our [six-bit demo](../examples/ldpc_demo.py), flipping bit `x3` makes checks `c2` and `c3` fail. The syndrome `[0, 1, 1]` is an exact calculation from the received word and the known matrix. The uncertainty comes from the channel. In the paper, the observation of a decryption failure can itself be wrong.

## What the tests establish

- **Probability estimates.** On small cycle-free graphs, the [inference tests](../tests/ldpc/test_belief_propagation.py) enumerate all valid words, weight them by the input probabilities and compare the resulting bit probabilities with BP. This checks more than the final bit decisions. The same exactness guarantee does not extend to graphs with cycles.
- **Convergence.** The [stopping tests](../tests/ldpc/test_convergence.py) cover stable messages, oscillating messages and the iteration limit. By default, the decoder declares convergence when every check-to-bit message changes by at most `1e-8` in one round.
- **Error tolerance.** The [experiment tests](../tests/ldpc/test_metrics.py) compare the decoded word with the original word, which the simulator knows. Passing every parity check only establishes that the output is a valid codeword. A different valid word still counts as a frame error.

### A case where convergence and accuracy disagree

These rows come from the [default benchmark](ldpc.md#example-results) using one 256-bit code, 100 frames per noise level, seed 42 and a limit of 100 rounds. Each percentage in the last three columns measures a separate outcome over the same 100 frames.

| Bit flip probability | Input bit error rate | Output bit error rate | Messages stabilized | All checks passed | Original word recovered |
|---:|---:|---:|---:|---:|---:|
| 5% | 4.96% | 0.20% | 98% | 98% | 97% |
| 10% | 9.93% | 7.59% | 68% | 17% | 17% |
| 20% | 19.86% | 19.86% | 100% | 0% | 0% |

At 5% noise, 98 outputs passed every check, but only 97 matched the transmitted word. One frame decoded to a different valid word. At 20% noise, all 100 runs reached stable messages and every output still violated at least one check. Reporting convergence alone would hide both outcomes.

## Why the query counts cannot be compared

[Table 1 of the paper](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=4) reports approximately 2,400 oracle calls for ML-KEM-512 and 2,950 for ML-KEM-768 at 95% oracle accuracy. These figures describe the authors’ complete experiments.

In our benchmark, a **round** updates messages using the same received word. An **oracle call** in the paper obtains an observation. Likewise, a 5% chance of flipping a transmitted bit and a 5% chance of an incorrect oracle response refer to different events. There is no conversion from our round counts or frame recovery rates to the paper’s query counts or key recovery rates.

On the tested synthetic codes, BP can reduce bit errors, and its messages can stabilize even when decoding fails. Neither benchmark establishes how many observations an ML-KEM experiment would require.
