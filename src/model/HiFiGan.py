from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()

        def conv(dilation, padding):
            return weight_norm(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    dilation=dilation,
                    padding=padding,
                )
            )

        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.LeakyReLU(0.1),
                conv(dilation, dilation * (kernel_size - 1) // 2),
                nn.LeakyReLU(0.1),
                conv(1, kernel_size // 2),
            )
            for dilation in (1, 3, 5)
        )

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


class MRF(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.blocks = nn.ModuleList(
            ResBlock(channels, kernel_size) for kernel_size in (3, 7, 11)
        )

    def forward(self, x):
        return sum(block(x) for block in self.blocks) / len(self.blocks)


class Generator(nn.Module):
    def __init__(
        self, in_channels=80, initial_channels=512, upsample_rates=(8, 8, 2, 2)
    ):
        super().__init__()
        self.input_conv = weight_norm(
            nn.Conv1d(in_channels, initial_channels, 7, padding=3)
        )
        self.stages = nn.Sequential()
        channels = initial_channels
        for stride in upsample_rates:
            padding = stride // 2
            upsample = nn.ConvTranspose1d(
                channels,
                channels // 2,
                stride + 2 * padding,
                stride,
                padding=padding,
            )
            self.stages.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1), weight_norm(upsample), MRF(channels // 2)
                )
            )
            channels //= 2
        self.output_conv = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel):
        x = self.stages(self.input_conv(mel))
        return self.output_conv(F.leaky_relu(x)).tanh()


class Descriptor(nn.Module):
    def __init__(self):
        super().__init__()
        self.periods = (2, 3, 5, 7, 11)
        self.period_stacks = nn.ModuleList(self._period_stack() for _ in self.periods)
        self.scale_stacks = nn.ModuleList(
            self._scale_stack(normalize)
            for normalize in (spectral_norm, weight_norm, weight_norm)
        )
        self.pool = nn.AvgPool1d(4, stride=2, padding=2)

    @staticmethod
    def _period_stack():
        return nn.ModuleList(
            weight_norm(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    (kernel, 1),
                    (stride, 1),
                    padding=(kernel // 2, 0),
                )
            )
            for in_channels, out_channels, kernel, stride in (
                (1, 32, 5, 3),
                (32, 128, 5, 3),
                (128, 512, 5, 3),
                (512, 1024, 5, 3),
                (1024, 1024, 5, 1),
                (1024, 1, 3, 1),
            )
        )

    @staticmethod
    def _scale_stack(normalize):
        return nn.ModuleList(
            normalize(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel,
                    stride,
                    kernel // 2,
                    groups=groups,
                )
            )
            for in_channels, out_channels, kernel, stride, groups in (
                (1, 128, 15, 1, 1),
                (128, 128, 41, 2, 4),
                (128, 256, 41, 2, 16),
                (256, 512, 41, 4, 16),
                (512, 1024, 41, 4, 16),
                (1024, 1024, 41, 1, 16),
                (1024, 1024, 5, 1, 1),
                (1024, 1, 3, 1, 1),
            )
        )

    @staticmethod
    def _score(x, stack):
        *layers, output_conv = stack
        features = []
        for layer in layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        output = output_conv(x)
        features.append(output)
        return output.flatten(1), features

    def forward(self, audio):
        outputs = []
        batch, channels, length = audio.shape
        for period, stack in zip(self.periods, self.period_stacks):
            padding = -length % period
            x = audio
            if padding:
                mode = "reflect" if padding < length else "replicate"
                x = F.pad(x, (0, padding), mode=mode)
            x = x.reshape(batch, channels, -1, period)
            outputs.append(self._score(x, stack))

        x = audio
        for scale, stack in enumerate(self.scale_stacks):
            if scale:
                x = self.pool(x)
            outputs.append(self._score(x, stack))
        scores, features = zip(*outputs)
        return list(scores), list(features)
