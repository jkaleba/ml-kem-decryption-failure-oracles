# Unlocking the True Potential of Decryption Failure Oracles

This group project analyzes the attack on ML-KEM described by Qian Guo, Denis Nabokov, and Thomas Johansson in [*Unlocking the True Potential of Decryption Failure Oracles*](https://www.usenix.org/conference/usenixsecurity26/presentation/guo-qian). We aim to implement the main components of the attack in a simulated environment and study how information about decryption failures can reveal a private key.

The authors report that recovering an **ML-KEM-512** private key required approximately **2,400 oracle queries** when the oracle correctly identified whether decryption had failed 95% of the time. This figure comes from [Table 1 of the paper](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf#page=4). We have yet to reproduce it.

## Project scope

The team is working on four areas.

1. ML-KEM and simulated decryption failure oracles
2. Mathematical modeling and adaptive query strategies
3. Low-density parity-check (LDPC) codes and belief propagation
4. Integration, experiments, and statistical evaluation

## Getting started

The [LDPC demo](examples/ldpc_demo.py) corrects a flipped bit with belief propagation and displays the Tanner graph. The [benchmark](examples/ldpc_benchmark.py) measures decoding accuracy and convergence on synthetic binary channels. See the [LDPC guide](docs/ldpc.md) for setup instructions, tests, and sample results.
