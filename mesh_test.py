import numpy as np
import os

import mesh_init as net
snn = net.snn
snn.stdp_setup(positive_update=False, negative_update=False)
snn.reset()

here = os.path.dirname(os.path.abspath(__file__))
trained_weights = os.path.join(here, "trained_weights.npy")
snn.synaptic_weights[:] = np.load(trained_weights)

def test_model(direct):
    folder = getattr(net, direct)

    for row, chan in enumerate(folder.chans):
        length = int(folder.valid[row].sum())
        for t in range(length - 1):
            charge = net.encode(folder.telemetry[row, t])
            for n in net.input_layer[chan]:
                snn.add_spike(t, n, charge)

            for cmd, c in net.command_layer[chan].items():
                if folder.commands[row, t, cmd]:
                    snn.add_spike(t, c, charge)

    snn.simulate(time_steps=(folder.num_steps + 3))
    spikes = snn.ispikes

    chans_fires = 0
    channels_flagged = 0
    for chan in folder.chans:
        chans_fires = int(spikes[:, net.anomaly_decision.idx].sum())
        if chans_fires > 0:
            channels_flagged += 1

    fires = int(spikes[:, net.anomaly_decision.idx].sum())    
    print("ANOMALIES DETECTED in", fires)
    print(f"Channels flagged: {channels_flagged}/{len(folder.chans)}")

test_model(direct='train')