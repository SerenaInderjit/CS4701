import torch
import pytest

from src.algorithms.cnn import ConvolutionalNeuralNetwork


@pytest.mark.parametrize("in_channels", [2, 3, 4, 12])
def test_forward_accepts_various_in_channels(in_channels):
    output_dim = 7
    model = ConvolutionalNeuralNetwork(output_dim=output_dim, in_channels=in_channels)

    assert model.state_dict()["features.0.weight"].shape == torch.Size([32, in_channels, 8, 8])

    output = model(torch.zeros(1, in_channels, 84, 84))

    assert output.shape == (1, output_dim)


def test_default_in_channels_unchanged():
    output_dim = 7
    model = ConvolutionalNeuralNetwork(output_dim=output_dim)

    assert model.state_dict()["features.0.weight"].shape == torch.Size([32, 4, 8, 8])

    output = model(torch.zeros(1, 4, 84, 84))

    assert output.shape == (1, output_dim)
