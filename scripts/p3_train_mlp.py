"""Train on the training split only. Keep the supplied reference weights untouched."""
import argparse
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.model import initialize
from utils.paths import BUILD


def loader(split):
    with np.load(BUILD / f"{split}.npz", allow_pickle=False) as z:
        tensors = TensorDataset(torch.from_numpy(z["x"]), torch.from_numpy(z["y"]))
    return DataLoader(tensors, batch_size=16, shuffle=(split == "train"))


def run_epoch(net, batches, optimizer=None):
    training = optimizer is not None
    net.train(training)
    loss_sum = correct = 0
    with torch.set_grad_enabled(training):
        for x, y in batches:
            if training:
                optimizer.zero_grad()
            logits = net(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
    return loss_sum / len(batches.dataset), correct / len(batches.dataset)


def train(seed):
    torch.set_num_threads(3)
    training, validation = loader("train"), loader("val")
    net = initialize(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    folder = BUILD / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, 31):
            loss, acc = run_epoch(net, training, optimizer)
            vloss, vacc = run_epoch(net, validation)
            writer.writerow([epoch, loss, acc, vloss, vacc])
            print(f"epoch {epoch:02} | train {acc:.2%} | validation (raw) {vacc:.2%}")
    target = folder / "M_epoch30_mlp.pth"
    torch.save(net.state_dict(), target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args().seed)
