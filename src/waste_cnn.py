"""WasteCNN V1 for the five frozen WasteSort classes."""

from collections import OrderedDict

from torch import Tensor, nn

from .manifest_dataset import CLASS_NAMES


class WasteCNN(nn.Module):
    class_names = CLASS_NAMES

    def __init__(self) -> None:
        super().__init__()
        channels = (3, 32, 64, 128, 256)
        self.features = nn.Sequential(OrderedDict(
            (f"block{index}", nn.Sequential(OrderedDict([
                ("conv", nn.Conv2d(incoming, outgoing, 3, stride=1, padding=1, bias=False)),
                ("bn", nn.BatchNorm2d(outgoing)),
                ("relu", nn.ReLU()),
                ("pool", nn.MaxPool2d(2, stride=2)),
            ])))
            for index, (incoming, outgoing) in enumerate(zip(channels, channels[1:]), 1)
        ))
        self.head = nn.Sequential(OrderedDict([
            ("gap", nn.AdaptiveAvgPool2d(1)),
            ("flatten", nn.Flatten()),
            ("dropout", nn.Dropout(0.3)),
            ("linear", nn.Linear(256, len(self.class_names))),
        ]))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(self.features(images))
