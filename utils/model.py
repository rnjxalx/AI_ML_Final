"""15개 동작을 구분하는 D5 MLP와 확률 후처리."""
import math

import numpy as np
import torch
from torch import nn

from utils.paths import CLASSES


class ActionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(30 * 104, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, len(CLASSES))
        )

    def forward(self, x):
        return self.network(x)


@torch.no_grad()
def initialize(seed):
    """기존 너비 비교 실험과 동일한 난수 순서와 초기 가중치를 적용한다."""
    torch.manual_seed(seed)
    # 기존 기준선(B0)이 소비한 난수를 재현해 DataLoader의 순서를 유지한다.
    nn.Linear(30 * 99, 128)
    nn.Linear(128, 64)
    nn.Linear(64, len(CLASSES))
    with torch.random.fork_rng(devices=[]):
        net = ActionMLP()
        rng = torch.Generator().manual_seed(seed)
        for i, layer in enumerate((net.network[1], net.network[3], net.network[5])):
            n = 30 * 99 if i == 0 else layer.in_features
            m = layer.out_features
            scale = 1 / math.sqrt(n)
            weights = (torch.rand((m, n), generator=rng) * 2 - 1) * scale
            if i == 0:
                # 프레임마다 새로 추가한 거리 다섯 열의 초기 가중치는 0이다.
                layer.weight.zero_()
                layer.weight.view(m, 30, 104)[:, :, :99].copy_(weights.view(m, 30, 99))
            else:
                layer.weight.copy_(weights)
            layer.bias.copy_((torch.rand(m, generator=rng) * 2 - 1) * scale)
    return net


def load_model(path):
    net = ActionMLP()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


@torch.inference_mode()
def predict(net, windows, clip_ids, lag=1):
    """현재와 0.5초 전의 원래 확률을 평균한다. 영상 경계를 넘지 않는다."""
    raw = net(torch.from_numpy(windows)).softmax(1).numpy().astype(float)
    ids = np.asarray(clip_ids)
    probs = raw.copy()
    idx = np.flatnonzero(ids[lag:] == ids[:-lag]) + lag
    probs[idx] = (raw[idx] + raw[idx - lag]) / 2
    return raw, probs
