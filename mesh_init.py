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

def taps(levels, t):    # 16 levels from last 61 steps
    return [levels[t - j * STRIDE] for j in range(TAPS)]

def build():    # Each channel network
    snn = SNN()
    input_layer = [[gate(snn, i) for i in range(LEVELS)] for j in range(TAPS)]                      # at least
    input_down_layer = [[gate(snn, LEVELS - 1 - i) for i in range(LEVELS)] for j in range(TAPS)]    # at most
    bias = gate(snn, 0.5)    # how close match must be
    lock = gate(snn, 0.5)    # quiet memories while storing; like BLIND (ac)
    clock = gate(snn, 0.5)    # pokes decision every pass
    anomaly_decision = gate(snn, 0.5)    # fire if no memory matched
    prototype_layer = [gate(snn, SMAX - 0.5) for p in range(CAP)]    # memories, one window each
    bits = [n for j in range(TAPS) for n in input_layer[j] + input_down_layer[j]]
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
        n=0, ready=np.full(CAP, -10**9), used=np.zeros(CAP),
    )

def reset(model):
    model.snn._weights[np.ix_(model.bits, model.protos)] = 0.0
    model.n = 0
    model.ready[:] = -10**9
    model.used[:] = 0

def present(model, tap_levels, B, t, imprint=None):    # True = nothing matched
    snn = model.snn
    inp = np.zeros((4, snn.num_neurons), np.float32)
    for j, l in enumerate(tap_levels):
        inp[0, model.up[j]] = l + 0.5
        inp[0, model.down[j]] = LEVELS - 1 - l + 0.5
    inp[0, model.bias] = 1.0
    inp[1, model.clock] = 1.0
    snn._weights[model.bias, model.protos] = np.floor(B)    # threshold for this pass
    snn._neuron_thresholds[model.protos] = SMAX - 0.5
    snn._neuron_thresholds[model.protos[model.n:]] = 1e12
    snn._neuron_thresholds[model.protos[np.nonzero(model.ready[:model.n] > t)[0]]] = 1e12    # Maturation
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

def imprint(model, tap_levels, t, ready):    # store window as a memory; an IMPRINT!
    if model.n < CAP:
        p = model.n
        model.n += 1
    else:
        p = int(np.argmin(model.used[:model.n]))    # if full overwrite least recently used
        model.snn._weights[model.bits, model.protos[p]] = 0.0
    present(model, tap_levels, 0.0, t, imprint=p)
    model.ready[p] = ready
    model.used[p] = t
