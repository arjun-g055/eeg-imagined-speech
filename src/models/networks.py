"""Braindecode networks with their default hyperparameters. Both return logits.

Two layers take most of the training time: the long temporal filter and the filter across all electrodes. They are
computed here as matrix multiplications, which is about 7 to 20 times faster on the Apple GPU. Weights, their names,
initial values and results stay those of Braindecode (tests/test_models.py compares them).
"""

from functools import partial

import torch
from braindecode.models import EEGNet, EEGTCNet
from torch.nn.functional import pad

# Class, the layers to replace (by name: kernel sizes can coincide with the electrode count) and their time axis.
NETWORKS = {
    "eegnet": (EEGNet, "conv_temporal", "conv_spatial", 3),
    "eegtcnet": (EEGTCNet, "eegnet_tc.conv1", "eegnet_tc.depthwise_conv", 2),
}


def temporal(conv, time_axis, x):
    """The (batch, 1, ...) -> (batch, filters, ...) convolution along time, as one banded matrix product."""
    x = x if time_axis == 3 else x.transpose(2, 3)
    batch, _, chans, _ = x.shape
    filters, kernel, padding = conv.out_channels, max(conv.kernel_size), max(conv.padding)
    x = pad(x, (padding, padding))
    n_in, n_out = x.shape[3], x.shape[3] - kernel + 1
    values = conv.weight.reshape(filters, 1, kernel).expand(filters, n_out, kernel).reshape(filters, -1)
    band = x.new_zeros(filters, n_in * n_out).index_copy(1, conv.band_index, values)
    band = band.view(filters, n_in, n_out).permute(1, 0, 2).reshape(n_in, filters * n_out)
    y = (x.reshape(batch * chans, n_in) @ band).view(batch, chans, filters, n_out).permute(0, 2, 1, 3)
    return y if time_axis == 3 else y.transpose(2, 3)


def spatial(conv, time_axis, x):
    """The depthwise convolution whose kernel covers every electrode, as a batched matrix product."""
    x = x if time_axis == 3 else x.transpose(2, 3)
    y = (conv.weight.reshape(1, conv.groups, -1, x.shape[2]) @ x).flatten(1, 2).unsqueeze(2)
    return y if time_axis == 3 else y.transpose(2, 3)


def build(name, n_chans, n_times, fast=True):
    """``fast=False`` gives the untouched Braindecode network."""
    network, temporal_name, spatial_name, time_axis = NETWORKS[name]
    net = network(n_chans=n_chans, n_outputs=4, n_times=n_times)
    if fast:
        # Only `forward` is replaced, so checkpoints are interchangeable with Braindecode's.
        conv = net.get_submodule(temporal_name)
        kernel, padding = max(conv.kernel_size), max(conv.padding)
        n_out = n_times + 2 * padding - kernel + 1
        start = torch.arange(n_out)[:, None]
        index = ((start + torch.arange(kernel)) * n_out + start).reshape(-1)
        conv.register_buffer("band_index", index, persistent=False)
        conv.forward = partial(temporal, conv, time_axis)
        conv = net.get_submodule(spatial_name)
        conv.forward = partial(spatial, conv, time_axis)
    return net
