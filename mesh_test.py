# Ayman Aghel 12/7/26
import numpy as np
import os

import mesh_init as net

print("'y' if yes, any other key if no:")
need_train = input("training? ")
if need_train:
    print("\nTRAINING:")
    import mesh_train

here = os.path.dirname(os.path.abspath(__file__))
trained_weights = os.path.join(here, "trained_weights.npy")
states = np.load(trained_weights, allow_pickle=True).item()

labeled_anomalies = 'labeled_anomalies.csv'

model = net.build()
react_model = net.build(cap=net.REACT_CAP)
cmd_model = net.build_cmd(net.train.num_cmds)
joint_models = {"+".join(chans): net.build(width=len(chans), cap=net.JOINT_CAP) for chans in states["groups"]}
 
print("\nTESTING:")
def restore(state, m=model):
    net.reset(m)
    n = state["n"]
    weights = np.unpackbits(state["weights"], axis=0, count=len(m.bits)).astype(np.float32)
    m.snn._weights[np.ix_(m.bits, m.protos[:n])] = weights
    m.n = n
    m.used[:n] = state["used"]
    m.ready[:n] = state["ready"]
    m.owner[:n] = state["owner"]
    return state["base"]

def armed(levels, base, m=model):
    th = base
    flags = np.zeros(levels.shape[-1], bool)
    last, peak, event = -10**9, 0.0, False
    for t in range(net.WINDOW, levels.shape[-1]):
        tap_levels = net.taps(levels, t)
        loose = net.present(m, tap_levels, net.ALPHA * base, t)
        if loose and net.present(m, tap_levels, th, t):
            flags[t] = True
            last, event = t, True
            if peak <= th or net.present(m, tap_levels, peak, t):
                probe = max(peak, th)
                while net.present(m, tap_levels, probe + 1.0, t):
                    probe += 1.0
                peak = float(np.floor(probe + 1.0))
            continue
        if event and t - last > net.MERGE:
            th = max(th, net.GAMMA * peak)
            event, peak = False, 0.0
        if loose and t - last > net.GAP:
            net.imprint(m, tap_levels, t, t + net.WINDOW + 1)
    return flags

def joint_flags(folder):    # linked groups decide together over the steps they share
    flags = {}
    for chans in states["groups"]:
        name = "+".join(chans)
        rows = [folder.chans.index(c) for c in chans]
        length = int(min(folder.valid[row].sum() for row in rows))
        levels = np.array([net.encode(folder.telemetry[row, :length]) for row in rows])
        base = restore(states["joint"][name], joint_models[name])
        print(f"Linked group {name} . . .")
        group_flags = armed(levels, base, joint_models[name])
        for c in chans:
            flags[c] = group_flags
    return flags

def reactions(levels, cmds, state):    # Learning what each cmd does to sensors; the REACTIONS
    base = restore(state, react_model)
    found = []
    for t, k in net.onsets(cmds):
        if t + net.WINDOW < len(levels) and state["seen"][k] >= net.REACT_SEEN:
            found.append((t, k, net.present(react_model, net.taps(levels, t + net.WINDOW), base, t, cmd=k)))
    return found

def command_check(levels, cmds, state):    # Check all commands for if seen in training, came in order unseen, value band unseen
    net.set_cmd(cmd_model, state)
    found = []
    prev = cmd_model.none
    for t, k in net.onsets(cmds):
        found.append((t, k, net.check_cmd(cmd_model, k, prev, levels[t] * net.BANDS // net.LEVELS)))
        prev = k
    return found

def explain(start, reacts, checks):    # print last command before an alarm
    before = [(t, k, new) for t, k, new in checks if start - net.WINDOW <= t <= start]
    if not before:
        return "no command before it"
    t, k, new = before[-1]
    words = f"cmd {k}, {start - t} steps before"
    if net.REACT != "off":
        react = [n for s, c, n in reacts if s == t and c == k]
        words += ", reaction " + ("not learned yet" if not react else "never learned" if react[0] else "known")
    if net.CMD_CHECK != "off":
        words += ", " + (", ".join(name for name, n in zip(("new command", "new order", "new band"), new) if n) or "command known")
    return words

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
    joint = joint_flags(folder)

    caught = {"SMAP": 0, "MSL": 0}
    total = {"SMAP": 0, "MSL": 0}
    false = 0
    channels_flagged = 0
    flagged_normal = 0
    normal = 0
    for row, chan in enumerate(folder.chans):
        length = int(folder.valid[row].sum())
        base = restore(states[chan])
        levels = net.encode(folder.telemetry[row, :length])
        flags = armed(levels, base)
        if chan in joint:
            flags[:len(joint[chan])] = joint[chan]
        cmds = folder.commands[row, :length]
        reacts = reactions(levels, cmds, states[chan]["react"])
        checks = command_check(levels, cmds, states[chan]["cmd"])
        for t, k, new in reacts:
            if net.REACT == "alarm" and new:
                flags[t:t + net.WINDOW + 1] = True
        for t, k, new in checks:
            if net.CMD_CHECK == "alarm" and new[0]:
                flags[t:t + net.WINDOW + 1] = True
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
        if "explain" in (net.REACT, net.CMD_CHECK):
            for a, b in found:
                print(f"    alarm {a}-{b} {'caught' if anomaly[a:b + 1].any() else 'false'}: {explain(a, reacts, checks)}")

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
