# Ayman Aghel 12/7/26
import numpy as np
import os

import mesh_init as net
snn = net.snn
snn.stdp_setup(positive_update=False, negative_update=False)
snn.reset()

here = os.path.dirname(os.path.abspath(__file__))
trained_weights = os.path.join(here, "trained_weights.npy")
snn.synaptic_weights[:] = np.load(trained_weights)

labeled_anomalies = 'labeled_anomalies.csv'

def test_model(direct):
    snn.reset()
    print(f"{direct}:")
    folder = getattr(net, direct)

    for row, chan in enumerate(folder.chans):
        length = int(folder.valid[row].sum())
        for t in range(length - 1):
            charge = net.encode(folder.telemetry[row, t])
            for n in net.input_layer[chan]:
                snn.add_spike(t, n, charge)
            charge_down = net.encode_down(folder.telemetry[row, t])
            for n in net.input_down_layer[chan]:
                snn.add_spike(t, n, charge_down)

            for cmd, c in net.command_layer[chan].items():
                if folder.commands[row, t, cmd]:
                    snn.add_spike(t, c, 1.0)

    snn.simulate(time_steps=(folder.num_steps + 3))
    spikes = snn.ispikes

    chans_fires = 0
    channels_flagged = 0
    for chan in folder.chans:
        chans_fires = int(spikes[:, net.diff_accumulator[chan].idx].sum())
        if chans_fires > 0:
            channels_flagged += 1

    fires_SMAP = int(spikes[:, net.anomaly_decision_SMAP.idx].sum())
    fires_MSL = int(spikes[:, net.anomaly_decision_MSL.idx].sum())
    print(f"SMAP anomalies detected in {fires_SMAP}/{folder.num_steps}")
    print(f"MSL anomalies detected in {fires_MSL}/{folder.num_steps}")
    print(f"Channels flagged: {channels_flagged}/{len(folder.chans)}")

    # SCORING:
    caught = 0
    missed = 0
    false = 0
    for chan, row, start, end in folder.anomalies:
        if spikes[start + 3 : end + 4, net.diff_accumulator[chan].idx].any():
            caught += 1
        else:
            missed += 1

    for row, chan in enumerate(folder.chans):
        fires = spikes[3 : folder.num_steps + 3, net.diff_accumulator[chan].idx]
        false += int((fires & folder.valid[row] & ~folder.anomaly[row]).sum())

    print(f"Anomalies caught: {caught}/{caught + missed}")
    print(f"False alarms: {false}")

test_model(direct='train')
test_model(direct='test')