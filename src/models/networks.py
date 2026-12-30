"""Braindecode networks with their default hyperparameters. Both return logits."""

from braindecode.models import EEGNet, EEGTCNet

NETWORKS = {"eegnet": EEGNet, "eegtcnet": EEGTCNet}


def build(name, n_chans, n_times):
    return NETWORKS[name](n_chans=n_chans, n_outputs=4, n_times=n_times)
