# Ayman Aghel 12/7/26
import numpy as np
import os

import mesh_init as net

here = os.path.dirname(os.path.abspath(__file__))
trained_weights = os.path.join(here, "trained_weights.npy")
states = np.load(trained_weights).item()

labeled_anomalies = 'labeled_anomalies.csv'

model = net.build()

def restore(chan):
    net.reset(model)
    state = states[chan]
    n = state["n"]
    weights = np.unpackbits(state["weights"], axis=0, count=len(model.bits)).astype(np.float32)
    model.snn._weights[np.ix_(model.bits, model.protos[:n])] = weights
    model.n = n
    model.used[:n] = state["used"]
    model.ready[:n] = state["ready"]
    return state["base"]

def armed(levels, base):
    th = base
    flags = np.zeros(len(levels), bool)
    last, peak, event = -10**9, 0.0, False
    for t in range(net.WINDOW, len(levels)):
        tap_levels = net.taps(levels, t)
        loose = net.present(model, tap_levels, net.ALPHA * base, t)
        if loose and net.present(model, tap_levels, th, t):
            flags[t] = True
            last, event = t, True
            if peak <= th or net.present(model, tap_levels, peak, t):
                probe = max(peak, th)
                while net.present(model, tap_levels, probe + 1.0, t):
                    probe += 1.0
                peak = float(np.floor(probe + 1.0))
            continue
        if event and t - last > net.MERGE:
            th = max(th, net.GAMMA * peak)
            event, peak = False, 0.0
        if loose and t - last > net.GAP:
            net.imprint(model, tap_levels, t, t + net.WINDOW + 1)
    return flags

def events(flags):
    found = []
    for i in np.nonzero(flags)[0]:
        if found and i - found[-1][1] <= net.MERGE:
            found[-1][1] = i
        else:
            found.append([i, i])
    return found

def test_model(direct):
    print(f"{direct}:")
    folder = getattr(net, direct)

    caught = {"SMAP": 0, "MSL": 0}
    total = {"SMAP": 0, "MSL": 0}
    false = 0
    channels_flagged = 0
    flagged_normal = 0
    normal = 0
    for row, chan in enumerate(folder.chans):
        length = int(folder.valid[row].sum())
        base = restore(chan)
        flags = armed(net.encode(folder.telemetry[row, :length]), base)
        found = events(flags)
        anomaly = folder.anomaly[row, :length]
        craft = folder.labels[chan]["craft"]
        chan_caught = 0
        chan_total = 0
        for c, r, start, end in folder.anomalies:
            if c == chan:
                chan_total += 1
                if any(a <= end and b >= start for a, b in found):
                    chan_caught += 1
        chan_false = sum(not anomaly[a:b + 1].any() for a, b in found)
        caught[craft] += chan_caught
        total[craft] += chan_total
        false += chan_false
        if found:
            channels_flagged += 1
        flagged_normal += int((flags & ~anomaly).sum())
        normal += int((~anomaly).sum())
        print(f"{chan:<6} caught {chan_caught}/{chan_total}  false alarms {chan_false}  prototypes {model.n}")      # prototypes is number of patterns channel has memorized at end

    hits = sum(caught.values())
    labeled = sum(total.values())
    precision = hits / max(hits + false, 1)
    recall = hits / max(labeled, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    print(f"SMAP anomalies caught: {caught['SMAP']}/{total['SMAP']}")
    print(f"MSL anomalies caught: {caught['MSL']}/{total['MSL']}")
    print(f"Channels flagged: {channels_flagged}/{len(folder.chans)}")
    print(f"Anomalies caught: {hits}/{labeled}")
    print(f"False alarms: {false}")
    print(f"Precision {precision:.3f}  recall {recall:.3f}  F1 {f1:.3f}")
    print(f"Normal time flagged: {100 * flagged_normal / max(normal, 1):.1f}%")

test_model(direct='train')
test_model(direct='test')
