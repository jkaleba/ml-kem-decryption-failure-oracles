# Part 3 scientific audit — discrete multivalued BP

This audit evaluates the synthetic analogue of the marginal updates in [Guo, Nabokov and Johansson, §§3.4.2–3.4.3 and Algorithm 2, line 25](https://www.usenix.org/system/files/usenixsecurity26-guo-qian.pdf#page=10). The observation is binary. Each hidden variable in the benchmark has three possible states.

The eight-variable experiment passed the graph and evidence checks. Its initial marginals agree with enumeration to floating-point precision. After the first linking batch, the graphs contain cycles and the same guarantee no longer applies. **A correct decision, an accurate posterior marginal and a stable message are three different outcomes.**

The [benchmark](../examples/discrete_benchmark.py) rerun reproduced the non-timing results in all 5,000 rows. The [test suite](../tests/ldpc) covers inference, synthetic observations, topology, convergence, exports and visualization of the discrete graph. These experiments establish behavior under the stated synthetic model.

## Graph structure and evidence accounting

There are eight isolated variable nodes before any measurements. At 14 observed bits, the first two factors touch variables 0–3 and 4–7 respectively. Each factor stores **one joint likelihood table for seven bits**. Each connected component is a star with four variable leaves. There are ten nodes, eight edges and two components. The cycle rank $E-V+C$ is zero. Representing each bit as its own factor over the same four variables would change the topology and introduce cycles.

The [topology audit](../examples/discrete_audit.py) checks the actual NetworkX snapshots using both component counts and a forest test. The design is shared across noise levels, so one pass per trial covers all five accuracies. All 100 initial graphs were forests. All 800 later snapshots were cyclic. The first linking batch gave rank 5 in these runs. The last gave 72 edges, 26 nodes, one component and rank 47. Scope partitions may repeat in other samples.

For a complete assignment $x$, the intended unnormalized joint weight after a batch is

$$
w(x)=\prod_i\pi_i(x_i)\prod_{a}\prod_{k\in a}
\rho^{[y_k=f_k(x_{S_a})]}(1-\rho)^{[y_k\ne f_k(x_{S_a})]}.
$$

At $\rho=1$ the bit contribution is an indicator. The inner product is valid because the noise draws are independent conditional on $x$. The bits need not be independent marginally.

- The [generator](../ldpc/discrete_experiment.py) adds each group's likelihood once. For seed 42, trial 40, the [audit test](../tests/ldpc/test_discrete_audit.py) reconstructed the product from raw predicates and uniform draws for every one of 6,561 assignments at all nine observed checkpoints and three accuracies (100%, 95%, 80%). The graph agreed before normalization with relative tolerance $10^{-12}$ and zero absolute tolerance.
- The [decoder](../ldpc/discrete_bp.py) starts each variable update from its original prior. A message omits the receiving edge. Each round replaces the previous factor messages. Old marginal estimates are never installed as priors. Tests compare warm and fresh runs against enumeration on independently generated forests and check that splitting seven rounds into three plus four on an unchanged cyclic graph preserves the result.
- Evidence can still return indirectly along cycles. The factorization contains no duplicate priors or observations in the checks above, but loopy BP can overstate confidence. The graph accepts repeated factors by design. A caller that submits the same measurement twice would explicitly count it twice.

## What the three measurements mean

1. **Marginal decision accuracy** counts individual posterior modes matching the known truth. Both methods break ties within $10^{-12}$ by selecting the lowest state index. The vector of marginal modes need not be a joint mode. Even a correct posterior may assign the largest probability to a state other than the sampled truth.
2. **Posterior marginal agreement** uses total variation distance $d_i=\frac12\sum_s|b_i(s)-p_i(s\mid y)|$ against exhaustive enumeration. We average over eight variables and then over trials. This assesses full marginal distributions under the stated model. It does not test the joint posterior, calibration under model mismatch or the validity of the observation model for another application.
3. **Numerical convergence** requires unchanged support and a maximum absolute change of at most $10^{-8}$ across normalized factor-to-variable log messages in one round. The cap is 50 rounds per update. A stable fixed point can be inaccurate. At 95% observation accuracy, the 91 converged final trials alone still had mean TV 0.00711 and three incorrect decisions.

### Results with pointwise 95% confidence intervals

The generated `summary.csv` includes all checkpoints and all trials, including capped updates. Entries in brackets are intervals. Accuracy and convergence are percentages.

| Bit accuracy | BP accuracy at 30 bits | Exact marginal decision accuracy | Converged at 30 bits |
|---:|---:|---:|---:|
| 100% | 100 [96.38, 100] | 100 [96.38, 100] | 96 [90.16, 98.43] |
| 99% | 99.625 [98.875, 100] | 100 [96.38, 100] | 100 [96.30, 100] |
| 95% | 96.75 [93.875, 99] | 99.625 [99, 100] | 91 [83.77, 95.19] |
| 90% | 85.375 [80.25, 90] | 91.875 [88, 95.375] | 65 [55.25, 73.64] |
| 80% | 58.25 [52.875, 63.75] | 66.625 [60.75, 72.5] | 33 [24.56, 42.69] |

| Bit accuracy | Forest TV at 14 bits | First cyclic TV at 16 bits | Final cyclic TV at 30 bits |
|---:|---:|---:|---:|
| 100% | 3.20e−17 | 0.03329 | 0 [0, 0] |
| 99% | 1.65e−15 | 0.04903 | 0.003753 [0.00000060, 0.01125] |
| 95% | 1.50e−15 | 0.07975 | 0.03490 [0.01385, 0.06129] |
| 90% | 1.40e−15 | 0.07004 | 0.12573 [0.09045, 0.16453] |
| 80% | 8.60e−16 | 0.03693 | 0.14648 [0.12968, 0.16395] |

The largest trial mean TV after 14 bits was $5.754\times10^{-15}$. Different checkpoints have different evidence as well as different topology, so differences between columns do not isolate a causal effect of adding cycles. More evidence did not consistently reduce approximation error.

### Why only 96% converged with noiseless observations

The [round-by-round replay](../examples/discrete_audit.py) follows the original warm starts through 28 bits. For the four capped trials it then applies the last batch and advances one round at a time through round 200. The reported benchmark still uses round 50. The following residuals compare rounds 49 and 50.

| Trial | Largest finite log-message change | Largest message probability change | Largest marginal change | Changes of support |
|---:|---:|---:|---:|---:|
| 40 | 3.51e154 | 0 | 0 | 0 |
| 45 | 7.22e126 | 0 | 0 | 0 |
| 60 | 1.10e121 | 0 | 0 | 0 |
| 62 | 4.28e143 | 0 | 0 | 0 |

Hard constraints and feedback through cycles keep suppressing alternatives. In trial 40, one normalized log entry went from about $-7.84\times10^{153}$ to $-4.30\times10^{154}$. Both exponentiate to zero in float64. The entry remains finite in log space and its change exceeds the tolerance. The largest finite log change grew further in all four runs through round 200.

All four trials already had correct decisions at the start of the final update. Reported marginal probabilities did not change during the replay. From round 2 onward the exponentiated messages also had zero measured change. The discrepancy comes from the log criterion on extremely small probabilities. There was no observed switching of decisions or support. The four final TV values were zero at machine precision. This does not prove exact equality in real arithmetic. Running indefinitely risks overflow of log magnitudes. No tolerance was relaxed and no capped run was relabeled.

## Numerical limits

The 200-round replay above extends **only the final update** after 50-round limits at earlier checkpoints. A separate stress test changed the limit at **every update**. It used the same 100 noiseless trials, seed 42, eight linking batches and tolerance $10^{-8}$. With NumPy configured to raise on overflow and invalid arithmetic, the following trials stopped on an overflow during log-message addition.

| Cap per update | Trials with overflow | Trial indices |
|---:|---:|---|
| 50 | 0/100 | None |
| 100 | 1/100 | 40 |
| 150 | 4/100 | 40, 45, 60, 62 |

With ordinary warning handling, trial 40 at a cap of 150 returned `converged=True` at the final checkpoint. Its factor messages had 71 negative infinities. Propagating possible states with Boolean operations yielded only seven structural zeros. Overflow can turn a finite log probability into negative infinity, which the [stopping rule](../ldpc/discrete_bp.py#L103) then treats as stable if it repeats. A run with overflow cannot support a convergence claim. No overflow occurred in the default sweep. This observation applies to the tested seeds and settings.

The [likelihood helper](../ldpc/discrete_experiment.py#L60) multiplies bit likelihoods in float64 before taking logs. A separate 400-bit stress case at 99% observation accuracy produced all zeros for positive likelihoods. The benchmark uses groups of seven bits and one bit.

## Scaling and resource use

The [scaling experiment](../examples/discrete_scaling.py) measures a separate cold update from uniform messages at 95% bit accuracy. It keeps ternary domains, four-variable factors, three linking batches and a five-round budget fixed. There are $n$ factors, $4n$ edges and $2.5n$ observations for $n$ variables. All 48 runs used five rounds. No joint-state enumeration or warm start enters these measurements.

| Variables | Mean inference ms [95% CI] | Mean peak traced MiB [95% CI] |
|---:|---:|---:|
| 8 | 2.34 [2.25, 2.44] | 0.02963 [0.02946, 0.02987] |
| 32 | 9.25 [8.95, 9.60] | 0.10615 [0.10615, 0.10615] |
| 128 | 38.57 [38.13, 39.00] | 0.41479 [0.41479, 0.41479] |
| 512 | 180.34 [169.09, 193.96] | 1.89911 [1.89911, 1.89911] |

The scaling command generates `scaling.png`, `scaling.csv` and `scaling_trials.csv`. Each size used 12 trials. The 64-fold increase in variables took about 77 times the elapsed time and 64 times the traced memory. This is a fixed-work comparison. It cannot predict time to convergence. With fixed degree, domain size and scope, storage and arithmetic per round grow linearly in the number of variables. Table size grows exponentially with factor arity. Enumeration grows as $3^n$ and remains restricted to eight variables.

Timing uses an untraced inference call and excludes graph generation, enumeration and plotting. A separate seeded replay starts Python's tracemalloc before building the graph and resets the peak immediately before inference, retaining live graph allocations. It measures the traced peak during inference, including the graph and workspace. It excludes interpreter startup, untraced native allocations and earlier temporary peaks. It cannot be interpreted as process RSS. Measurements used Windows x64, Python 3.12.10, NumPy 2.5.5 and SciPy 1.18.1. Machine load, allocator reuse and execution order can affect measurements.

## Statistical scope and remaining assumptions

- The main sweep uses 100 independent synthetic trials. Each trial shares truth, predicates, partitions and noise draws across levels and checkpoints. Its eight decisions are dependent. The unit resampled is a whole trial. Neither 800 variable decisions nor 5,000 records are independent replicates.
- For means, the benchmark takes the 2.5th and 97.5th percentiles of 5,000 bootstrap means, seed 2026, using matched trial order. Convergence uses Wilson intervals across trials. At perfect observed decision accuracy, the main sweep uses the lower two-sided Clopper–Pearson bound for the probability of an entirely correct trial as a conservative lower bound on mean accuracy. The corresponding upper bound on expected errors is eight times its complement.
- Intervals are pointwise. They do not provide simultaneous coverage or significance tests for differences. Bootstrap intervals can be unreliable for rare failures and small samples. Zero-width intervals reflect constant recorded values or rounding. In particular, zero observed TV does not rule out nonzero error on another sample. Runtime intervals describe variation during this run only.
- Independent ternary priors $(0.2,0.5,0.3)$, fixed random predicates, known noise rates and independent conditional flips are modeling assumptions. Priors and noise match the data generator. Misspecification and correlated errors were not tested. Group likelihoods and the reference weights use ordinary float64 products with short groups and per-bit reference normalization. Longer or more extreme experiments may underflow. Dense log-domain BP preserves hard zeros but cannot detect all globally inconsistent cyclic evidence.
- The exact comparison is a finite enumeration in floating point. Both decision methods use the same tie rule. The experiment measures mean marginal entropy, not joint entropy. A low entropy alone cannot establish that the estimates are correct.

## Reference review and reproduction

Checked the [USENIX prepublication](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf) against the [comparison](ldpc-paper-comparison.md). Table 1 is on PDF page 4. Section 3.1 begins on page 5 and the noise law and Lemma 1 appear on page 6. Section 3.4.1 starts on page 8. Sections 3.4.2–3.4.3 and Figure 3 are on page 9. Algorithm 2 and Figure 4 are on page 10. Algorithm 2 line 15 concerns initialization, lines 16–24 handle batches, line 25 invokes decoding on accumulated data and line 27 obtains estimates. The threshold on line 19 governs selection. The paper refers to its reference [16] for the decoder framework. Our message equations follow [Kschischang, Frey and Loeliger, Eqs. (5)–(6), PDF page 5](https://www.mit.edu/~6.454/www_fall_2002/lizhong/factorgraph.pdf#page=5). Neither the particular BP schedule nor the diagnostic and statistical choices here are attributed to Guo et al.

From the repository root with the [existing environment](../README.md#run-the-tests-and-experiments), run the benchmark before the audit. The commands save their outputs locally under `results/discrete/`. The audit reads `trials.csv` and writes `topology.csv` and `residuals.csv`. The scaling command runs independently.

~~~powershell
.\.venv\Scripts\python.exe -m examples.discrete_benchmark
.\.venv\Scripts\python.exe -m examples.discrete_audit
.\.venv\Scripts\python.exe -m examples.discrete_scaling
.\.venv\Scripts\python.exe -m pytest -q
~~~
