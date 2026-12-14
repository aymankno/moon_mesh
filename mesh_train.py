# Ayman Aghel 12/7/26
import pandas as pd
import numpy as np
from pathlib import Path

import mesh_init as net
snn = net.snn

Apos = [0.004]
snn.stdp_setup(Apos=Apos, positive_update=True)

BATCH = 27

chans = list(enumerate(net.train.chans))
for b in range(0, len(chans), BATCH):
    snn.reset()
    batch = chans[b:b + BATCH]
    for row, chan in batch:
        length = int(net.train.valid[row].sum())
        for t in range(length - 1):
            charge = net.encode(net.train.telemetry[row, t])
            for n in net.input_layer[chan]:
                snn.add_spike(t, n, charge)
            charge_down = net.encode_down(net.train.telemetry[row, t])
            for n in net.input_down_layer[chan]:
                snn.add_spike(t, n, charge_down)

            cmds_on = []
            for cmd, c in net.command_layer[chan].items():
                if net.train.commands[row, t, cmd]:
                    snn.add_spike(t, c, 1.0)
                    cmds_on.append(cmd)

            next_charge = net.encode(net.train.telemetry[row, t + 1])           # example of encode; scale to -1 to 1
            levels = [k for k in range(25) if next_charge > (k + 1) * 0.5]
            next_charge_down = net.encode_down(net.train.telemetry[row, t + 1])
            levels_down = [k for k in range(25) if next_charge_down > net.DOWN_THRESH[k]]
            if cmds_on:
                layers = [net.command_predict_layer[chan][cmd] for cmd in cmds_on]
                layers_down = [net.command_predict_down_layer[chan][cmd] for cmd in cmds_on]
            else:
                layers = [net.predict_layer[chan]]
                layers_down = [net.predict_down_layer[chan]]
            for layer in layers:
                for k in levels:
                    snn.add_spike(t + 2, layer[k], 20.0)
            for layer in layers_down:
                for k in levels_down:
                    snn.add_spike(t + 2, layer[k], 20.0)

    steps = max(int(net.train.valid[row].sum()) for row, chan in batch) + 2
    print(f"Training channels {b + 1}-{b + len(batch)} of {len(chans)} . . .")
    snn.simulate(steps, sparse=True)

np.save("trained_weights.npy", np.array(snn.synaptic_weights))
print("Training completed, weights saved.")
