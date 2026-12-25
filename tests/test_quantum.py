import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("qiskit")
pytest.importorskip("qiskit_machine_learning")
from models.quantum_layer import build_quantum_layer

def test_qnn_dimensions_and_backward():
    layer, circuit, qnn = build_quantum_layer(2, 1)
    assert qnn.num_inputs == 2
    x = torch.tensor([[0.1, -0.2]], dtype=torch.float32, requires_grad=True)
    y = layer(x)
    assert y.shape == (1, 2)
    y.sum().backward()
    assert x.grad is not None
