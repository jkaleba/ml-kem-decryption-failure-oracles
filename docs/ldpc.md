# LDPC module

See [Part 3 compared with the paper](ldpc-paper-comparison.md) for the differences between the synthetic decoder and the published model, and what the tests establish.

The first demo flips bit `x3` in a valid six-bit word. Checks `c2` and `c3` both depend on that bit, so the expected syndrome is `[0 1 1]`. In the graph, the circles represent bits and the squares represent checks. Each edge corresponds to a 1 in the parity-check matrix.

## Setup

Run these commands from the repository root in PowerShell with Python 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the demo and tests

```powershell
.\.venv\Scripts\python.exe -m examples.ldpc_demo
.\.venv\Scripts\python.exe -m pytest -q tests/ldpc
```

The demo opens a Matplotlib window. For a terminal-only run, set `$env:MPLBACKEND = "Agg"` before starting the demo.

## Simulate noise

The synthetic code uses a binary parity-check matrix `H`. Its rows are checks and its columns are bits. A valid word satisfies every check, so `(H @ sent) % 2` is zero. The regular matrix generator supports lengths divisible by eight. Each bit participates in three checks and each check involves six bits.

Compute the generator `G` once per matrix. Binary row reduction accounts for redundant checks. Each of the `G.shape[0]` information bits selects a row of `G`, and the encoder XORs those rows together. The channel flips each bit independently with probability 0.05 and leaves the input unchanged.

```python
import numpy as np

from ldpc.synthetic_data import (
    generator_matrix, make_regular_matrix, sample_codeword, simulate_bsc,
)

rng = np.random.default_rng(42)
H = make_regular_matrix(128, rng)
G = generator_matrix(H)
sent = sample_codeword(G, rng)
received = simulate_bsc(sent, 0.05, rng)
print(np.mean(sent != received))
```

## Decode a word

Continue the example above with the same matrix and assumed channel error probability.

```python
from ldpc.belief_propagation import BeliefPropagation

decoder = BeliefPropagation(H)
result = decoder.decode(received, error_probability=0.05, max_iterations=50)
print(result.probabilities[:3])
print(result.converged, result.unsatisfied_checks)
print(np.mean(sent != result.decoded_bits))
```

Reuse the decoder for different words with the same matrix. Each call starts with fresh messages. For independent soft observations, `decoder.infer(prior)` accepts one probability of a one per bit. Both methods return a `DecodingResult`.

| Field | Meaning |
|---|---|
| `probabilities` | One row per bit, with columns for zero and one |
| `decoded_bits` | Most probable value per bit, with ties assigned to zero |
| `iterations` | Completed rounds of message updates |
| `converged` | Every check-to-bit message changed by at most `tolerance` in the last round |
| `unsatisfied_checks` | Number of nonzero entries in the final syndrome |
| `execution_time_ms` | Inference time excluding matrix preparation and channel simulation |
| `decision_history` | Hard decisions at initialization and after each round |

### How the messages work

The decoder stores log-likelihood ratios (LLRs), computed as `log(P(0) / P(1))`. Positive values favor zero. On the first round, a bit sends its channel LLR to each neighboring check. Each check sends back a message indicating which value would make the parity even.

For each destination bit, the check multiplies `tanh(LLR / 2)` over the other bits, then applies twice the inverse hyperbolic tangent. Prefix and suffix products let us leave out each recipient even if a factor is zero. Each bit adds the incoming LLRs to its channel LLR, then subtracts the recipient's contribution before sending a new message. Finite bounds on logarithm and inverse hyperbolic tangent inputs keep extreme probabilities numerically safe.

The decoder stops when messages stabilize (default tolerance `1e-8`) or the iteration limit is reached. A stable set of probabilities can still yield a failed check, and a valid codeword can differ from the transmitted word. Measure these outcomes separately. On small cycle-free graphs the tests verify the marginals against exhaustive enumeration. With cycles, inference is approximate.

## Measure performance

Run one condition from Python to obtain an `ExperimentResult` for the experiment framework.

```python
from ldpc.metrics import run_experiment

result = run_experiment(
    length=128, error_probability=0.05, max_iterations=50, trials=100, seed=42
)
print(result.ber_before, result.ber_after, result.frame_error_rate)
```

Bit error rate (BER) counts wrong bits across all frames. Frame error rate (FER) counts frames with any wrong bit. The convergence rate measures stable messages, while the valid codeword rate measures zero syndromes. Mean iteration count and inference time include frames that reached the iteration cap.

The same length and seed reproduce one parity-check matrix, transmitted words and random noise draws across settings. Timing varies by machine and run. The code rate is `information_bits / length`. Change the seed to sample a different code.

`mean_remaining_errors` reports the average number of wrong hard decisions per frame. Round zero uses the initial channel decisions. Frames that converge early keep their last decisions for subsequent rounds so each average covers the full trial set.

## Run the benchmark

Run the complete sweep from the repository root.

```powershell
.\.venv\Scripts\python.exe -m examples.ldpc_benchmark
```

By default the sweep uses lengths 32, 64, 128 and 256, bit flip probabilities of 0%, 1%, 5%, 10%, 15% and 20%, and iteration limits of 5, 10, 20, 50 and 100. Each of the 120 conditions uses 100 frames with seed 42. A smaller run can use a separate output directory.

```powershell
.\.venv\Scripts\python.exe -m examples.ldpc_benchmark --lengths 32 64 --noise 0.01 0.05 --limits 10 20 --trials 25 --seed 7 --output results/ldpc/quick
```

Each run replaces the following files in its output directory (default `results/ldpc/`, ignored by Git).

| File | Contents |
|---|---|
| `summary.csv` | Input settings, code dimension and aggregate metrics for every condition |
| `rounds.csv` | Mean remaining errors per round for every condition |
| `ber_after.png` | Output BER and expected input BER versus channel noise |
| `mean_iterations.png` | Average decoding rounds versus channel noise |
| `convergence_rate.png` | Fraction of frames with stable messages versus channel noise |
| `remaining_errors.png` | Errors by round at the largest word length |

All four plots use the largest iteration limit in the sweep. To plot a different limit, pass it alone with `--limits`.

### Example results

The default run used one 256-bit code with 128 information bits for the rows below. Each row summarizes 100 frames with a 100-round limit.

| Channel noise | Input BER | Output BER | Frame error rate | Stable messages | Mean rounds |
|---:|---:|---:|---:|---:|---:|
| 0% | 0.00% | 0.00% | 0% | 100% | 3.00 |
| 1% | 1.04% | 0.00% | 0% | 100% | 6.46 |
| 5% | 4.96% | 0.20% | 3% | 98% | 14.52 |
| 10% | 9.93% | 7.59% | 83% | 68% | 71.43 |
| 15% | 14.89% | 14.88% | 100% | 100% | 27.35 |
| 20% | 19.86% | 19.86% | 100% | 100% | 16.08 |

At 5% noise the decoder recovered 97 of 100 frames exactly. At 20% noise all messages stabilized, yet every frame contained errors. These measurements describe a single seeded binary channel experiment. They do not measure ML-KEM key recovery or oracle query counts.
