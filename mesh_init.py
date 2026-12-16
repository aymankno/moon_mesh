# Ayman Aghel 12/7/26
from superneuromat import SNN
import numpy as np
import csv
import json
from pathlib import Path
from types import SimpleNamespace
rng = np.random.default_rng(0)

test_folder = "/Users/aymanaghel/Desktop/moon_mesh/test"
train_folder = "/Users/aymanaghel/Desktop/moon_mesh/train"
anomalies_csv = "/Users/aymanaghel/Desktop/moon_mesh/labeled_anomalies.csv"

VALUE_COL = 0
INH = -1e4    # silences a neuron
TEACH = 1e5    # teacher spike, forces a fire
LEVELS = 32    # levels per value
TAPS = 16    # points per window
STRIDE = 4    # steps between points
SPAN = 2.0    # encodes values -2 to +2
CAP = 1024    # max memories per channel
LEARN_FRAC = 0.7    # first 70% of train learns, rest calibrates
K = 1.2    # threshold margin
D0 = 0.1    # noise floor per point
ALPHA = 0.3    # under this = familiar, no new memory
GAMMA = 0.8    # ratchet, thresh -> 0.8 x alarm peak
GAP = 200    # calm steps before learning again
MERGE = 100    # alarms this close = one event
CROSS = True    # cross-channel memories on
LINK_RATE = 0.5    # share of changes made together to link channels
LINK_LIFT = 5.0    # times more often together than chance
LINK_MIN = 5    # changes needed before judging a link
JOINT_CAP = 512    # max memories per linked group
REACT = "explain"    # command reactions: "explain", "alarm" or "off"
REACT_K = 3.0    # reaction threshold margin
REACT_SEEN = 3    # times a command is seen before its reaction can alarm
REACT_CAP = 1024    # max reaction memories per channel
CMD_CHECK = "explain"    # new command check: "explain", "alarm" or "off"
BANDS = 4    # value bands for command check

WINDOW = (TAPS - 1) * STRIDE    # window length - 1 (60)
SMAX = TAPS * (LEVELS + 1)    # perfect match score
FLOOR = TAPS * D0 / (2 * SPAN) * LEVELS    # lowest threshold allowed

# MATCH CHANNELS, ANOMALIES
def chan_key(chan):                     # for sorting
    letter, num = chan.split("-")
    return letter, int(num)

def load_labels(path=anomalies_csv):       # CSV to dict
    labels = {}
    with open(path) as f:
        next(f)
        for row in csv.reader(f):
            if not row:
                continue
            chan, craft, seqs, kind, num_values = row
            if chan not in labels:
                labels[chan] = {"craft": craft, "seqs": [], "kind": [], "num_values": int(num_values)}
            labels[chan]["seqs"] += json.loads(seqs)
            labels[chan]["kind"] += kind.strip("[]").split(", ")
    return labels

def match_channels(folder, path=anomalies_csv):            # match each channel to row in the csv
    labels = load_labels(path)

    files = {}
    for f in Path(folder).glob("*.npy"):
        files[f.stem] = f

    chans = sorted([c for c in files if c in labels], key=chan_key)
    skipped = sorted([c for c in files if c not in labels], key=chan_key)

    series = []
    cmd_series = []
    for chan in chans:
        data = np.load(files[chan])
        series.append(data[:, VALUE_COL])
        cmd_series.append(data[:, VALUE_COL + 1:])

    num_steps = max(len(s) for s in series)
    num_cmds = max(c.shape[1] for c in cmd_series)
    telemetry = np.zeros((len(chans), num_steps), dtype=np.float32)
    commands = np.zeros((len(chans), num_steps, num_cmds), dtype=bool)
    anomaly = np.zeros((len(chans), num_steps), dtype=bool)
    valid = np.zeros((len(chans), num_steps), dtype=bool)

    for i, s in enumerate(series):
        telemetry[i, :len(s)] = s
        commands[i, :len(s), :cmd_series[i].shape[1]] = cmd_series[i]
        valid[i, :len(s)] = True
        if folder == test_folder:
            for start, end in labels[chans[i]]["seqs"]:
                anomaly[i, start:end + 1] = True

    anomalies = []
    for i, chan in enumerate(chans):
        edges = np.diff(np.r_[0, anomaly[i].astype(np.int8), 0])
        starts = np.nonzero(edges == 1)[0]
        ends = np.nonzero(edges == -1)[0] - 1
        for start, end in zip(starts, ends):
            anomalies.append((chan, i, int(start), int(end)))

    return SimpleNamespace(                                         # for import into other file, ex. train
        chans=chans, skipped=skipped, labels=labels,
        telemetry=telemetry, commands=commands, anomaly=anomaly, valid=valid,
        anomalies=anomalies,
        num_channels=len(chans), num_steps=num_steps, num_cmds=num_cmds,
    )

test = match_channels(test_folder)
train = match_channels(train_folder)

def need_print():                           # I have frequent prints.. best to add!
    if __name__ == "__main__":
        return True
    else:
        return False
    
if need_print():
    for name, data in (("TRAIN", train), ("TEST", test)):
        print()
        print(f"{name}: {data.num_channels} channels, {data.num_steps} steps")
        if data.skipped:
            print("No labels for:", data.skipped)
        for chan, row, start, end in data.anomalies:
            print(f"{chan:<6} row {row:<3} {start}-{end}  {data.labels[chan]['craft']}")
        print("Anomaly steps (any channel):", int(data.anomaly.any(0).sum()))
    print("Same rows in train and test:", train.chans == test.chans)
    print()

# SNN INITIALIZTION:
def gate(snn, thresh):
    return snn.create_neuron(threshold=thresh)

def encode(value):    # value 0-31
    return np.clip(np.round((np.clip(value, -SPAN, SPAN) + SPAN) / (2 * SPAN) * (LEVELS - 1)), 0, LEVELS - 1).astype(int)

def taps(levels, t):    # 16 levels from last 61 steps, for each channel in a group
    return [row[t - j * STRIDE] for row in np.atleast_2d(levels) for j in range(TAPS)]

def onsets(cmds):    # (step, command) each time a command turns on
    start = cmds & ~np.vstack([np.zeros((1, cmds.shape[1]), bool), cmds[:-1]])
    return list(zip(*np.nonzero(start)))

def run(snn, inp, learn=False):    # clear, feed one inp row per step, return spikes
    snn._do_positive_update = snn._do_stdp = learn
    snn._input_spikes = inp
    snn._internal_states[:] = 0.0
    snn._spikes = np.zeros(snn.num_neurons, snn.dbin)
    snn.spike_train = [snn._spikes.copy()]
    snn.simulate(len(inp) - 1, use="cpu")
    return snn.spike_train

def build(width=1, cap=CAP):    # Each channel network; width = channels linked together
    snn = SNN()
    input_layer = [[gate(snn, i) for i in range(LEVELS)] for j in range(TAPS * width)]                      # at least
    input_down_layer = [[gate(snn, LEVELS - 1 - i) for i in range(LEVELS)] for j in range(TAPS * width)]    # at most
    bias = gate(snn, 0.5)    # how close match must be
    lock = gate(snn, 0.5)    # quiet memories while storing; like BLIND (ac)
    clock = gate(snn, 0.5)    # pokes decision every pass
    anomaly_decision = gate(snn, 0.5)    # fire if no memory matched
    smax = TAPS * width * (LEVELS + 1)    # perfect match score
    prototype_layer = [gate(snn, smax - 0.5) for p in range(cap)]    # memories, one window each
    bits = [n for j in range(TAPS * width) for n in input_layer[j] + input_down_layer[j]]
    for p in prototype_layer:
        for b in bits:
            snn.create_synapse(b, p, 0.0, stdp_enabled=True)    # An empty memory because stdp fills
        snn.create_synapse(bias, p, 0.0)
        snn.create_synapse(lock, p, INH)
        snn.create_synapse(p, anomaly_decision, INH)
    snn.create_synapse(clock, anomaly_decision, 1.0)
    snn.stdp_setup(Apos=[1.0], positive_update=True)    # one fire = weight 0 -> 1
    snn.manual_setup = True
    snn.setup(sparse=False, dtype=np.float32)
    return SimpleNamespace(
        snn=snn, bias=bias.idx, lock=lock.idx, clock=clock.idx, decision=anomaly_decision.idx,
        up=np.array([[n.idx for n in row] for row in input_layer]),
        down=np.array([[n.idx for n in row] for row in input_down_layer]),
        bits=np.array([b.idx for b in bits]),
        protos=np.array([p.idx for p in prototype_layer]),
        smax=smax, floor=FLOOR * width, cap=cap,
        n=0, ready=np.full(cap, -10**9), used=np.zeros(cap), owner=np.full(cap, -1),    # owner = command a memory belongs to
    )

def reset(model):
    model.snn._weights[np.ix_(model.bits, model.protos)] = 0.0
    model.n = 0
    model.ready[:] = -10**9
    model.used[:] = 0
    model.owner[:] = -1

def present(model, tap_levels, B, t, imprint=None, cmd=-1):    # True = nothing matched
    snn = model.snn
    inp = np.zeros((4, snn.num_neurons), np.float32)
    for j, l in enumerate(tap_levels):
        inp[0, model.up[j]] = l + 0.5
        inp[0, model.down[j]] = LEVELS - 1 - l + 0.5
    inp[0, model.bias] = 1.0
    inp[1, model.clock] = 1.0
    snn._weights[model.bias, model.protos] = np.floor(B)    # threshold for this pass
    snn._neuron_thresholds[model.protos] = model.smax - 0.5
    snn._neuron_thresholds[model.protos[model.n:]] = 1e12
    snn._neuron_thresholds[model.protos[np.nonzero(model.ready[:model.n] > t)[0]]] = 1e12    # Maturation
    snn._neuron_thresholds[model.protos[np.nonzero(model.owner[:model.n] != cmd)[0]]] = 1e12    # other commands' memories stay shut
    if imprint is not None:    # Locks other, force this one
        inp[0, model.lock] = 1.0
        inp[1, model.protos[imprint]] = TEACH
        snn._neuron_thresholds[model.protos[imprint]] = 0.5
    snn._do_positive_update = snn._do_stdp = imprint is not None
    snn._input_spikes = inp
    snn._internal_states[:] = 0.0
    snn._spikes = np.zeros(snn.num_neurons, snn.dbin)
    snn.spike_train = [snn._spikes.copy()]
    snn.simulate(3, use="cpu")
    fired = snn.spike_train[2][model.protos[:model.n]].astype(bool)
    model.used[:model.n][fired] = t    # remembering what matched
    return bool(snn.spike_train[3][model.decision])

def imprint(model, tap_levels, t, ready, cmd=-1):    # store window as a memory; an IMPRINT!
    if model.n < model.cap:
        p = model.n
        model.n += 1
    else:
        p = int(np.argmin(model.used[:model.n]))    # if full overwrite least recently used
        model.snn._weights[model.bits, model.protos[p]] = 0.0
    model.owner[p] = cmd
    present(model, tap_levels, 0.0, t, imprint=p, cmd=cmd)
    model.ready[p] = ready
    model.used[p] = t

# CROSS-CHANNEL:
def build_link(crafts):    # change neuron per channel, pair neuron per two channels on one craft
    snn = SNN()
    change_layer = [gate(snn, 0.5) for c in crafts]    # value moved this step
    pairs = [(a, b) for a in range(len(crafts)) for b in range(a + 1, len(crafts)) if crafts[a] == crafts[b]]
    pair_layer = [gate(snn, 1.5) for p in pairs]    # both moved this step
    for (a, b), p in zip(pairs, pair_layer):
        snn.create_synapse(change_layer[a], p, 1.0)
        snn.create_synapse(change_layer[b], p, 1.0)
    snn.manual_setup = True
    snn.setup(sparse=False, dtype=np.float32)
    return SimpleNamespace(
        snn=snn, pairs=pairs,
        change=np.array([n.idx for n in change_layer]), pair=np.array([n.idx for n in pair_layer]),
    )

def link(data):    # groups of channels that move together
    lengths = data.valid.sum(1)
    lm = build_link([data.labels[c]["craft"] for c in data.chans])
    inp = np.zeros((data.num_steps + 2, lm.snn.num_neurons), np.float32)
    for row in range(data.num_channels):
        inp[1:lengths[row], lm.change[row]] = np.diff(encode(data.telemetry[row, :lengths[row]])) != 0
    spikes = np.array(run(lm.snn, inp))
    group = list(range(data.num_channels))
    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for (a, b), p in zip(lm.pairs, lm.pair):
        n = min(lengths[a], lengths[b])
        moved_a = int(spikes[1:n + 1, lm.change[a]].sum())
        moved_b = int(spikes[1:n + 1, lm.change[b]].sum())
        together = int(spikes[:, p].sum())
        quiet = min(moved_a, moved_b)
        if quiet >= LINK_MIN and together >= LINK_RATE * quiet and together * n >= LINK_LIFT * moved_a * moved_b:
            group[root(a)] = root(b)
    found = {}
    for row in range(data.num_channels):
        found.setdefault(root(row), []).append(data.chans[row])
    return [g for g in found.values() if len(g) > 1]

# COMMANDS:
def build_cmd(num_cmds):    # Each channel's command memory
    snn = SNN()
    command_layer = [gate(snn, 0.5) for k in range(num_cmds)]
    previous_layer = [gate(snn, 0.5) for j in range(num_cmds + 1)]    # last one = no command yet
    band_layer = [gate(snn, 0.5) for b in range(BANDS)]    # value band when command came
    lock = gate(snn, 0.5)    # quiet known neurons while storing
    clock = gate(snn, 0.5)    # pokes decisions every pass
    known_cmd = [gate(snn, 0.5) for k in range(num_cmds)]    # seen this command
    known_order = [[gate(snn, 1.5) for k in range(num_cmds)] for j in range(num_cmds + 1)]    # seen j then k, needs both
    known_band = [[gate(snn, 1.5) for b in range(BANDS)] for k in range(num_cmds)]    # seen k at band b, needs both
    new_cmd = gate(snn, 0.5)    # fire if no known neuron answered
    new_order = gate(snn, 0.5)
    new_band = gate(snn, 0.5)
    for k in range(num_cmds):
        snn.create_synapse(command_layer[k], known_cmd[k], 0.0, stdp_enabled=True)
        snn.create_synapse(known_cmd[k], new_cmd, INH)
        for j in range(num_cmds + 1):
            snn.create_synapse(previous_layer[j], known_order[j][k], 0.0, stdp_enabled=True)
            snn.create_synapse(command_layer[k], known_order[j][k], 0.0, stdp_enabled=True)
            snn.create_synapse(known_order[j][k], new_order, INH)
        for b in range(BANDS):
            snn.create_synapse(band_layer[b], known_band[k][b], 0.0, stdp_enabled=True)
            snn.create_synapse(command_layer[k], known_band[k][b], 0.0, stdp_enabled=True)
            snn.create_synapse(known_band[k][b], new_band, INH)
    for n in known_cmd + [n for row in known_order for n in row] + [n for row in known_band for n in row]:
        snn.create_synapse(lock, n, INH)
    for d in (new_cmd, new_order, new_band):
        snn.create_synapse(clock, d, 1.0)
    snn.stdp_setup(Apos=[1.0], positive_update=True)
    snn.manual_setup = True
    snn.setup(sparse=False, dtype=np.float32)
    return SimpleNamespace(
        snn=snn, lock=lock.idx, clock=clock.idx, none=num_cmds,
        cmd=np.array([n.idx for n in command_layer]),
        prev=np.array([n.idx for n in previous_layer]),
        band=np.array([n.idx for n in band_layer]),
        known_cmd=np.array([n.idx for n in known_cmd]),
        known_order=np.array([[n.idx for n in row] for row in known_order]),
        known_band=np.array([[n.idx for n in row] for row in known_band]),
        new=np.array([new_cmd.idx, new_order.idx, new_band.idx]),
    )

def cmd_state(cm):    # what the command memory has learned
    w = cm.snn._weights
    return {
        "cmd": w[cm.cmd, cm.known_cmd] > 0.5,
        "order": w[cm.prev[:, None], cm.known_order] > 0.5,
        "band": w[cm.band[None, :], cm.known_band] > 0.5,
    }

def set_cmd(cm, state):    # load a learned (or blank) command memory
    w = cm.snn._weights
    w[cm.cmd, cm.known_cmd] = state["cmd"]
    w[cm.prev[:, None], cm.known_order] = state["order"]
    w[cm.cmd[None, :], cm.known_order] = state["order"]
    w[cm.cmd[:, None], cm.known_band] = state["band"]
    w[cm.band[None, :], cm.known_band] = state["band"]

def check_cmd(cm, k, prev, band, teach=False):    # [new command, new order, new band]
    inp = np.zeros((4, cm.snn.num_neurons), np.float32)
    inp[0, [cm.cmd[k], cm.prev[prev], cm.band[band]]] = 1.0
    inp[1, cm.clock] = 1.0
    new = run(cm.snn, inp)[3][cm.new].astype(bool)
    if teach and new.any():    # store what was new; lock quiets the rest
        inp[0, cm.lock] = 1.0
        inp[1, np.array([cm.known_cmd[k], cm.known_order[prev, k], cm.known_band[k, band]])[new]] = TEACH
        run(cm.snn, inp, learn=True)
    return new
