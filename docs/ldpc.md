# LDPC module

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

Use a seeded NumPy generator for reproducible bit flips. The channel returns a new word and leaves the input unchanged.

```python
import numpy as np

from ldpc.synthetic_data import simulate_bsc

rng = np.random.default_rng(42)
sent = np.zeros(10000, dtype=int)
received = simulate_bsc(sent, 0.05, rng)
print(np.mean(sent != received))
```

The current module detects failed checks. Belief propagation, error correction and benchmark metrics are future work.
