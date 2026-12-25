# Hybrid Quantum-Classical Neural Network for MNIST

A laptop-friendly research/learning implementation of a hybrid CNN + differentiable
Qiskit quantum neural network (QNN). The CNN compresses 28×28 MNIST images to
2 or 4 bounded features; a Qiskit `EstimatorQNN` processes them through a
`ZZFeatureMap` + `RealAmplitudes` circuit, exposed to PyTorch with `TorchConnector`.

## Project goals

- Binary MNIST classification (digits 0 and 1) with 2 qubits.
- Four-class extension (digits 0, 1, 2 and 3) with 4 qubits.
- End-to-end training with PyTorch autograd and Qiskit quantum gradients.
- Classical CNN baseline for comparison.
- Loss/accuracy plots, gradient audit, confusion matrix and a separate noisy
  AerSimulator circuit demonstration.

> This is a simulator-based educational project. It does not demonstrate quantum
> speedup or real-QPU execution. The noisy circuit demo is separate from the
> trained TorchConnector model. Results depend on the laptop, versions, sample
> count, random seed and training time; do not claim benchmark accuracy until
> you have run the experiment and recorded your actual results.

## Requirements

- Windows 10/11, macOS or Linux (steps below are for Windows PowerShell).
- 64-bit Python 3.10, 3.11 or 3.12.
- Git and a code editor such as VS Code.
- Internet connection for package installation and first MNIST download.
- 8 GB RAM recommended; CPU is sufficient. Training can be slow because
  quantum simulation and gradient calculations are expensive.

## Windows installation

1. Install Python 3.11 (64-bit) from https://www.python.org/downloads/.
   During installation, select **Add Python to PATH**.
2. Install Git from https://git-scm.com/downloads.
3. Install VS Code from https://code.visualstudio.com/.
4. Extract this repository ZIP. Open the extracted folder in VS Code.
5. In VS Code choose **Terminal → New Terminal** and run:

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the same terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If installation fails due to a package/platform mismatch, copy the complete error
message and check the Python version before changing package versions.

## Run the project

Start with the small binary experiment:

```powershell
python main.py --mode binary --epochs 3
```

Default data subset: 500 training and 200 test images, batch size 16. The MNIST
dataset downloads automatically the first time. For a quicker smoke test:

```powershell
python main.py --mode binary --epochs 1 --train-limit 80 --test-limit 40
```

Run the four-class extension (4 qubits):

```powershell
python main.py --mode multiclass --epochs 3
```

Train and compare hybrid and classical models:

```powershell
python main.py --mode compare --epochs 3
```

Run a quantum gradient check:

```powershell
python -m src.gradient_audit
```

Run the standalone noisy-circuit demonstration:

```powershell
python -m src.noise_demo --shots 2048
```

Evaluate a saved binary hybrid model and create a confusion matrix:

```powershell
python -m src.evaluate --mode binary --checkpoint outputs/hybrid_model.pt
```

Run tests:

```powershell
python -m pytest tests -v
```

## Output files

Training writes model checkpoints (`*.pt`), JSON metrics and plots to `outputs/`.
The `.gitignore` intentionally excludes downloaded MNIST data, generated results,
virtual environments and checkpoints. Add selected plots to the repository
manually if you want to show your actual experiment results on GitHub.

## Architecture

```mermaid
flowchart TD
    A[MNIST 28x28 grayscale image] --> B[Classical CNN feature extractor]
    B --> C[Linear bottleneck: 2 or 4 features]
    C --> D[pi times tanh feature scaling]
    D --> E[ZZFeatureMap]
    E --> F[RealAmplitudes variational circuit]
    F --> G[Pauli Z expectation values]
    G --> H[PyTorch classifier]
    H --> I[CrossEntropyLoss]
    I --> J[Backpropagation and Adam]
```

## Repository layout

```text
hybrid-quantum-classical-mnist/
├── main.py
├── config.py
├── models/
│   ├── quantum_layer.py
│   ├── hybrid_net.py
│   └── classical_net.py
├── src/
│   ├── data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradient_audit.py
│   ├── noise_demo.py
│   └── utils.py
├── tests/
├── requirements.txt
├── LICENSE
└── README.md
```

## Understanding the quantum layer

`ZZFeatureMap` encodes the bottleneck features. `RealAmplitudes` contains trainable
variational parameters. `EstimatorQNN` returns one Pauli-Z expectation value per
qubit, and `TorchConnector` makes the QNN callable as a PyTorch layer. The
bottleneck uses `π * tanh(x)` to keep angles bounded.

## GitHub upload

Create a new empty repository at https://github.com/new. Do not initialize it
with a README if you already have this project README. In PowerShell, from the
project root:

```powershell
git init
git add .
git status
git commit -m "Initial commit: hybrid quantum classical MNIST"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/hybrid-quantum-classical-mnist.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. GitHub may open a browser
for authentication. Never upload passwords, access tokens, `.venv`, datasets,
or large model checkpoints.

## Before adding results to your resume

Run the experiments yourself. Record Python/Qiskit versions, sample counts,
epochs, runtime, and actual test accuracy. Include the generated plots and
describe the work honestly as a simulator-based hybrid QML project. Do not
claim quantum advantage or use target benchmark values as measured results.

## Troubleshooting

- `py` is not recognized: reinstall Python and enable **Add Python to PATH**.
- Activation is blocked: use the process-scoped execution-policy command above.
- Import errors: activate `.venv`, then run `python -m pip install -r requirements.txt`.
- First run is slow: MNIST downloads once; QNN simulation is CPU-intensive.
  Reduce `--train-limit`, `--test-limit`, `--epochs` or increase patience.
- Memory problems: keep `--batch-size 8` or 16 and close other heavy apps.
- Qiskit API mismatch: capture `python -m pip freeze` and the full traceback
  before changing dependency versions.
