import os
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

import sys
import torch
import pickle
import numpy as np
from pathlib import Path
from torch import nn

from util import torch_float32_to_np_uint8, np_uint8_to_torch_float32

class CIFARVGG(nn.Module):

    def __init__(
        self, in_channels, out_dim, hidden_dim=512, num_blocks=3, kernel_size=3
    ):
        super(CIFARVGG, self).__init__()
        self.kernel_size = kernel_size
        self.filter_sizes = [128] * num_blocks

        # conv/pooling blocks
        self.conv_blocks = [self._vgg_block(in_channels, self.filter_sizes[0])]
        for i in range(1, num_blocks):
            self.conv_blocks.append(
                self._vgg_block(self.filter_sizes[i - 1], self.filter_sizes[i])
            )
        self.conv_blocks = nn.Sequential(*self.conv_blocks)

        # classification head
        self.flatten = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.filter_sizes[-1], hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def _vgg_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, self.kernel_size, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(
                out_channels, out_channels, self.kernel_size, stride=1, padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(self.kernel_size),
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        x = self.flatten(x)
        out = self.classifier(x)
        return out


def infer_image(image_path):
    model = torch.load("final.pt", map_location=torch.device('cpu'), weights_only=False)
    model.eval()
    
    image = pickle.loads(image_path.read_bytes())

    # Convert
    image = torch.from_numpy(image)
    image = image.unsqueeze(0)

    # We want a problem space attack, so make sure the input is 
    # realistically quantized.
    image = torch_float32_to_np_uint8(image)
    image = np_uint8_to_torch_float32(image)

    # Predict
    logits = model(image)
    prediction = torch.argmax(logits).item()

    print(prediction)


if __name__ == "__main__":
    infer_image(Path(sys.argv[1]))
