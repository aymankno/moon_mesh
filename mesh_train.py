# Ayman Aghel 12/7/26
import pandas as pd
import numpy as np
from pathlib import Path

import mesh_init as net
snn = net.snn

Apos = [0.004]
snn.stdp_setup(Apos=Apos, positive_update=True)

for row, chan in enumerate(net.train.chans):
    length = int(net.train.valid[row].sum())
    for t in range(length - 1):
        charge = net.encode(net.train.telemetry[row, t])
        for n in net.input_layer[chan]:
            snn.add_spike(t, n, charge)

        cmds_on = []
        for cmd, c in net.command_layer[chan].items():
            if net.train.commands[row, t, cmd]:
                snn.add_spike(t, c, 1.0)
                cmds_on.append(cmd)

        next_charge = net.encode(net.train.telemetry[row, t + 1])           # example of encode; scale to -1 to 1
        levels = [k for k in range(25) if next_charge > (k + 1) * 0.5]
        if cmds_on:
            layers = [net.command_predict_layer[chan][cmd] for cmd in cmds_on]
        else:
            layers = [net.predict_layer[chan]]
        for layer in layers:
            for k in levels:
                snn.add_spike(t + 2, layer[k], 20.0)

print("Teacher spikes added, training . . .")
snn.simulate(net.train.num_steps + 2)
np.save("trained_weights.npy", np.array(snn.synaptic_weights))
print("Training completed, weights saved.")
