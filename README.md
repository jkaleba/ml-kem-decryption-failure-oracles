# Unlocking the True Potential of Decryption Failure Oracles

This group project analyzes the attack on ML-KEM described by Qian Guo, Denis Nabokov, and Thomas Johansson in [*Unlocking the True Potential of Decryption Failure Oracles*](https://www.usenix.org/conference/usenixsecurity26/presentation/guo-qian). We aim to implement the main components of the attack in a simulated environment and study how information about decryption failures can reveal a private key.

The authors report that recovering an **ML-KEM-512** private key required approximately **2,400 oracle queries** when the oracle correctly identified whether decryption had failed 95% of the time. This figure comes from [Table 1 of the paper](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=4). We have yet to reproduce it.

## Project scope

The team is working on four areas.

1. ML-KEM and simulated decryption failure oracles
2. Mathematical modeling and adaptive query strategies
3. Multivalued belief propagation on synthetic factor graphs
4. Integration, experiments, and statistical evaluation

## Part 1 — ML-KEM and simulated decryption failure oracle

The [ML-KEM laboratory](mlkem_oracle/kem_lab.py) verifies honest key establishment
using OpenSSL 3.5+ (all three standardized parameter sets). The separate
[simulated DF channel](mlkem_oracle/oracle.py) implements independent symmetric
observation noise with configurable accuracy and seeded simulation. It consumes
synthetic ground-truth bits only and does not expose a cryptographic secret or
an actual decapsulation failure flag.

The [controlled polynomial decoding laboratory](mlkem_oracle/decoder_lab.py)
also implements the final message encoding and decoding operations of FIPS 203
(Algorithm 14, line 20 and Algorithm 15, line 7). It automatically computes
whether a fresh synthetic 32-byte message was recovered after a random
perturbation of its 256 coefficients, then applies the same noisy channel.
The perturbation is independent of any key or real ciphertext; its uniform
distribution is a laboratory choice, not a model of the natural ML-KEM
failure probability. The diagnostic benchmark compares empirical rates
against exact probabilities of this synthetic experiment.

From the repository root, with Python 3.12 and OpenSSL 3.5+ on PATH:

```powershell
python -m examples.mlkem_smoke --algorithm all --trials 3
python -m unittest discover -s tests/mlkem_oracle -v
python -m examples.oracle_benchmark --seed 42 --per-class 10000
python -m examples.decoder_benchmark
```

The recorded run passed 23 tests and 9/9 honest key-establishment trials.
The simulated channel measured 94.945% accuracy with target accuracy 95%
over 20,000 balanced synthetic observations. This measures the observation
channel, not key recovery. See the [Part 1 documentation (Polish)](docs/part1-mlkem-oracle.md)
for the paper comparison, interface contract, limitations, and experimental results.
See also the [decoder laboratory report](docs/part1-decoder-lab.md) for the extended
experiment and its exact reference probabilities.

## Part 3 — Discrete inference on synthetic observations

Part 3 studies how accurately [DiscreteBP](ldpc/discrete_bp.py) estimates **a probability distribution for each multivalued hidden variable** as noisy observations accumulate. [FactorGraph](ldpc/factor_graph.py) holds the original priors and the likelihood tables. This models the decoder's role in [Guo, Nabokov and Johansson, §§3.4.2–3.4.3](https://www.usenix.org/system/files/usenixsecurity26-guo-qian.pdf#page=10).

The [synthetic experiment](ldpc/discrete_experiment.py) uses eight ternary variables. Each observation is a bit, so `binary_likelihood()` translates noisy bits into likelihoods over ternary assignments. Synthetic accuracy and observation counts cannot be interpreted as ML-KEM recovery rates or query counts.

### Run the tests and experiments

From the repository root in PowerShell, use Python 3.12 and the existing dependencies. Skip the first two commands if the environment is ready.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m examples.discrete_benchmark
.\.venv\Scripts\python.exe -m examples.discrete_audit
.\.venv\Scripts\python.exe -m examples.discrete_scaling
```

The default benchmark writes `trials.csv`, `summary.csv`, `estimates.png` and `convergence.png` to `results/discrete/`. Git ignores this directory. Rerunning the commands replaces the generated files. For a separate quick run, append `--trials 5 --batches 2 --seed 7 --output results/quick` to the benchmark command. Use `--max-iterations` and `--tolerance` to change the stopping rule.

**Numerical limits.** The default 50-round cap applies separately to each update. Raising it across all batches can overflow log messages on noiseless cyclic graphs and produce a misleading convergence flag. The [audit](docs/part3-audit.md#numerical-limits) distinguishes this failure from a capped update. The tested likelihood groups contain at most seven bits.

### Variables, factors and observations

[Section 3.1 and Lemma 1](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=6) describe a finite hidden variable, a binary predicate and independent bit noise. For an observed bit $y_a$ with accuracy $\rho$, the likelihood $\psi_a(x_{S_a})$ is $\rho$ when the predicate on group $S_a$ equals $y_a$, and $1-\rho$ otherwise. At 100% accuracy, impossible states retain zero mass. For independent priors $\pi_i$ and conditionally independent observation noise, Bayes' rule gives the synthetic model

$$
P(x\mid y)=\frac{1}{Z}\prod_i \pi_i(x_i)\prod_a \psi_a(x_{S_a}).
$$

`FactorGraph` normalizes nonnegative prior weights. States are zero-based indices into each variable's own vector. A factor is a nonnegative table with one axis per variable in the supplied scope order. We can multiply several likelihoods on the same group into one table. This preserves the joint model and avoids introducing short cycles within that group. Dense tables cost space proportional to the product of domain sizes, so keep scopes small.

```python
from ldpc.factor_graph import FactorGraph
from ldpc.discrete_bp import DiscreteBP

graph = FactorGraph([[0.2, 0.5, 0.3], [0.6, 0.4]])
bp = DiscreteBP(graph)
graph.add_factor([0, 1], [[0.9, 0.1], [0.1, 0.9], [0.9, 0.1]])
first = bp.infer()
graph.add_factor([1], [0.05, 0.95])
second = bp.infer(max_iterations=50, tolerance=1e-8)
print(first.marginals[0], second.marginals[0], second.estimates)
```

To visualize this graph, run the following after the example above. Circles represent variables and squares represent likelihood factors. The display numbers nodes from one.

```python
from ldpc.tanner_graph import plot_tanner_graph

plot_tanner_graph(graph.to_networkx())
```

### How inference works

[Sections 3.4.2–3.4.3](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=9) specify the decoder's role and marginal outputs. Algorithm 2 calls the decoder without giving its edge equations. Our [implementation](ldpc/discrete_bp.py) uses the sum-product rule of [Kschischang, Frey and Loeliger, Eqs. (5)–(6)](https://www.mit.edu/~6.454/www_fall_2002/lizhong/factorgraph.pdf#page=5), with each prior absorbed into the variable update. For neighboring factors $N(i)$, one round sends

$$
m_{i\to a}(x_i)\propto \pi_i(x_i)\prod_{b\in N(i)\setminus\{a\}}m_{b\to i}(x_i),
$$

$$
m_{a\to i}(x_i)\propto \sum_{x_{S_a\setminus\{i\}}}
\psi_a(x_{S_a})\prod_{j\in S_a\setminus\{i\}}m_{j\to a}(x_j).
$$

Each message excludes its recipient. The marginal uses **all** incoming messages multiplied by the prior and normalized. Products become sums of logs, and sums over assignments use log-sum-exp. A locally impossible message or marginal raises `InconsistentEvidence`. BP cannot detect every global contradiction on a cycle.

Existing edges keep their messages between calls. New factor messages start uniform. Each update uses all factors once in the model and retains the original priors. Reusing the previous marginal as an extra prior would count old evidence twice. Construct a new `DiscreteBP(graph)` to start fresh. The default stopping rule requires every normalized factor-to-variable log probability to change by at most $10^{-8}$ with unchanged support, or stops after 50 rounds and reports `converged=False`. With no factors the result is the prior at round zero. These are implementation choices. On trees, full propagation yields exact marginals. On cycles, estimates can depend on initialization and may remain inaccurate even after convergence.

### What the experiment measures

The [experiment](ldpc/discrete_experiment.py) reproduces the §3.1 noise law and the accumulated-evidence update in [Algorithm 2, line 25](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=10). It approximates the grouping in Figure 3 with random truth tables. The initial PMFs use Bayesian marginalization. The experiment omits adaptive selection, cryptographic encodings, oracle interaction and post-processing. The [methodology comparison](docs/ldpc-paper-comparison.md) identifies which details the paper leaves open.

With seed 42, each of 100 trials draws eight independent ternary states with probabilities $(0.2,0.5,0.3)$. We reuse each truth, design and uniform noise draws across accuracies. Two disjoint groups supply seven bits each. Eight further batches add two bits each. Each row below summarizes 800 variable decisions at **30 observed bits**. Rounds, convergence and milliseconds refer to the last BP update including runs that reached the cap. Entropy is the mean over individual BP marginals in bits. Exact decisions use marginals from all $3^8=6{,}561$ assignments.

| Bit accuracy | Mean wrong out of 8 | BP accuracy | Exact accuracy | Entropy | Mean rounds | Converged | Mean ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 0.00 | 100% | 100% | 0.0000 | 3.93 | 96% | 4.41 |
| 99% | 0.03 | 99.625% | 100% | 0.0003 | 4.57 | 100% | 5.55 |
| 95% | 0.26 | 96.750% | 99.625% | 0.0498 | 12.04 | 91% | 13.65 |
| 90% | 1.17 | 85.375% | 91.875% | 0.3119 | 25.81 | 65% | 28.95 |
| 80% | 3.34 | 58.250% | 66.625% | 0.9772 | 44.31 | 33% | 48.40 |

The [scientific audit](docs/part3-audit.md) reports **95% confidence intervals** and explains the graph structure, incremental evidence accounting and limitations. The generated `summary.csv` pairs estimates with lower and upper bounds in columns ending in `_lo` and `_hi`. The audit command reads the default trial records. The separate [scaling benchmark](examples/discrete_scaling.py) measures cold updates on 8 to 512 variables without enumeration.

After 14 bits the graph was a forest. Across all 500 initial updates the largest trial mean marginal total variation distance from enumeration was below $6\times10^{-15}$. Later batches introduce cycles. At 95% bit accuracy, BP accuracy rose from 75.125% to 96.750%, with a final mean distance of 0.0349. At 99%, every final update converged but three estimates were wrong. At 100%, all final decisions were correct even though four trials reached the limit without stable messages. Timing varies by machine.
