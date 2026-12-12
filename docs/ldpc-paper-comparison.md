# Part 3 — LDPC and belief propagation compared with the paper

**The module demonstrates belief propagation (BP) on synthetic binary codes. It does not reproduce the paper’s ML-KEM decoder.** Both use local messages to update probability estimates. The main difference is what the unknown variables represent and where the uncertainty enters the model.

In [*Unlocking the True Potential of Decryption Failure Oracles*](https://www.usenix.org/conference/usenixsecurity26/presentation/guo-qian), Qian Guo, Denis Nabokov and Thomas Johansson study how much can be inferred from imperfect observations of decryption failures. Our [synthetic experiment](ldpc.md#run-the-benchmark) asks how accurately a decoder can reconstruct a binary word after a noisy channel flips some of its bits.

## How the four Part 3 tasks compare

| Task | Repository implementation | Paper |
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

The evidence from Part 3 supports a narrower conclusion. On the tested synthetic codes, BP can reduce bit errors, and its messages can stabilize even when decoding fails. The benchmark does not establish how many observations an ML-KEM experiment would require.
