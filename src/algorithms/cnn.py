import torch
import torch.nn as nn

PIXEL_VALUE_MAX = 255.0

class ConvolutionalNeuralNetwork(nn.Module):

    def __init__(self, output_dim: int, conv_channels=(32, 64, 64), hidden_dim=512, frame_size=84,
                 in_channels: int = 4, dueling: bool = False):
        super().__init__()
        self.dueling = dueling

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, conv_channels[0], kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d( conv_channels[0], conv_channels[1], kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(conv_channels[1], conv_channels[2], kernel_size=3, stride=1),
            nn.ReLU()
        )

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, frame_size, frame_size)
            feature_size = self.features(dummy).flatten(1).shape[1]

        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(feature_size, hidden_dim), nn.ReLU())
        self.output = nn.Linear(hidden_dim, output_dim)
        # Dueling head (Wang et al., 2016), DQN only: `output` becomes the
        # advantage stream A(s, a) and `value` a separate state-value stream
        # V(s). Q(s, a) = V(s) + A(s, a) - mean_a A(s, a). Most states have
        # actions that barely matter, so V can be learned from every
        # transition instead of only through the action that was taken.
        if dueling:
            self.value = nn.Linear(hidden_dim, 1)

    def forward(self, observation):
        observation = observation.float() / PIXEL_VALUE_MAX
        features = self.features(observation)
        hidden = self.shared(features)
        if self.dueling:
            advantage = self.output(hidden)
            return self.value(hidden) + advantage - advantage.mean(dim=-1, keepdim=True)
        return self.output(hidden)