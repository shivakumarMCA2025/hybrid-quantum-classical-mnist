import pytest
torch = pytest.importorskip("torch")
from models.classical_net import ClassicalMNISTClassifier

def test_classical_output_shape():
    model = ClassicalMNISTClassifier(2)
    output = model(torch.rand(3, 1, 28, 28))
    assert output.shape == (3, 2)
