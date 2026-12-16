# Ayman Aghel 12/7/26
import numpy as np

import mesh_init as net

def learn(model, levels):
    for t in range(net.WINDOW, len(levels)):
        tap_levels = net.taps(levels, t)
        if model.n == 0 or net.present(model, tap_levels, 0.0, -1):
            net.imprint(model, tap_levels, -1, -10**9)

def calibrate(model, levels):
    th0 = 0.0
    for t in range(net.WINDOW, len(levels)):
        tap_levels = net.taps(levels, t)
        while net.present(model, tap_levels, th0, -1):
            th0 += 1.0
    return th0

model = net.build()
states = {}
for row, chan in enumerate(net.train.chans):
    print(f"Training channel {row + 1} of {len(net.train.chans)} ({chan}) . . .")
    net.reset(model)
    length = int(net.train.valid[row].sum())
    levels = net.encode(net.train.telemetry[row, :length])
    split = int(length * net.LEARN_FRAC)
    learn(model, levels[:split])
    th0 = calibrate(model, levels[split:])
    weights = model.snn._weights[np.ix_(model.bits, model.protos[:model.n])] > 0.5
    states[chan] = {
        "n": model.n, "weights": np.packbits(weights, axis=0),
        "used": model.used[:model.n].copy(), "ready": model.ready[:model.n].copy(),
        "base": max(net.K * th0, net.FLOOR, 1e-9),
    }

np.save("trained_weights.npy", states)
print("Training completed, weights saved.")
