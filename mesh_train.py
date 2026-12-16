# Ayman Aghel 12/7/26
import numpy as np

import mesh_init as net

def learn(model, levels):
    for t in range(net.WINDOW, levels.shape[-1]):
        tap_levels = net.taps(levels, t)
        if model.n == 0 or net.present(model, tap_levels, 0.0, -1):
            net.imprint(model, tap_levels, -1, -10**9)

def calibrate(model, levels):
    th0 = 0.0
    for t in range(net.WINDOW, levels.shape[-1]):
        tap_levels = net.taps(levels, t)
        while net.present(model, tap_levels, th0, -1):
            th0 += 1.0
    return th0

def learn_reactions(model, levels, cmds, split):    # what each command does over the next 61 steps
    seen = np.zeros(cmds.shape[1], int)
    hold = []
    for t, k in net.onsets(cmds):
        if t + net.WINDOW >= len(levels):
            continue
        seen[k] += 1
        tap_levels = net.taps(levels, t + net.WINDOW)
        if t >= split:
            hold.append((k, tap_levels))
        elif net.present(model, tap_levels, 0.0, -1, cmd=k):
            net.imprint(model, tap_levels, -1, -10**9, cmd=k)
    th0 = 0.0
    for k, tap_levels in hold:
        if (model.owner[:model.n] == k).any():
            while net.present(model, tap_levels, th0, -1, cmd=k):
                th0 += 1.0
    for k, tap_levels in hold:
        if net.present(model, tap_levels, 0.0, -1, cmd=k):
            net.imprint(model, tap_levels, -1, -10**9, cmd=k)
    return seen, th0

def learn_commands(cm, levels, cmds):    # which commands, in what order, at what band
    prev = cm.none
    for t, k in net.onsets(cmds):
        net.check_cmd(cm, k, prev, levels[t] * net.BANDS // net.LEVELS, teach=True)
        prev = k

def save(model, th0, margin=net.K):
    weights = model.snn._weights[np.ix_(model.bits, model.protos[:model.n])] > 0.5
    return {
        "n": model.n, "weights": np.packbits(weights, axis=0),
        "used": model.used[:model.n].copy(), "ready": model.ready[:model.n].copy(),
        "owner": model.owner[:model.n].copy(), "base": max(margin * th0, model.floor, 1e-9),
    }

model = net.build()
react_model = net.build(cap=net.REACT_CAP)
cmd_model = net.build_cmd(net.train.num_cmds)
blank = net.cmd_state(cmd_model)
states = {"groups": net.link(net.train) if net.CROSS else [], "joint": {}}
print("Linked channels:", states["groups"])

for chans in states["groups"]:
    print(f"Training linked group {'+'.join(chans)} . . .")
    rows = [net.train.chans.index(c) for c in chans]
    length = int(min(net.train.valid[row].sum() for row in rows))
    levels = np.array([net.encode(net.train.telemetry[row, :length]) for row in rows])
    split = int(length * net.LEARN_FRAC)
    joint_model = net.build(width=len(rows), cap=net.JOINT_CAP)
    learn(joint_model, levels[:, :split])
    states["joint"]["+".join(chans)] = save(joint_model, calibrate(joint_model, levels[:, split:]))

for row, chan in enumerate(net.train.chans):
    print(f"Training channel {row + 1} of {len(net.train.chans)} ({chan}) . . .")
    net.reset(model)
    length = int(net.train.valid[row].sum())
    levels = net.encode(net.train.telemetry[row, :length])
    split = int(length * net.LEARN_FRAC)
    learn(model, levels[:split])
    th0 = calibrate(model, levels[split:])
    states[chan] = save(model, th0)
    cmds = net.train.commands[row, :length]
    net.reset(react_model)
    seen, th0 = learn_reactions(react_model, levels, cmds, split)
    states[chan]["react"] = dict(save(react_model, th0, net.REACT_K), seen=seen)
    net.set_cmd(cmd_model, blank)
    learn_commands(cmd_model, levels, cmds)
    states[chan]["cmd"] = net.cmd_state(cmd_model)

np.save("trained_weights.npy", states)
print("Training completed, weights saved.")
