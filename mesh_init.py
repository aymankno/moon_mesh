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
INH = -1e6
PREDICT_THRESH = 0.05
CMD_W = 20.0                # command weight; weight from cmd neuron to it's predict layer
STAY_W = 0.06
DOWN_THRESH = [14.0 - (i + 2) * 0.5 for i in range(24)] + [0.5]

snn = SNN()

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
def gate(thresh):
    return snn.create_neuron(threshold=thresh)

def thermometer(floor):
    return [gate(max((i+1) * 0.5, floor)) for i in range(25)] 

def encode(value):                              # to fix values to match that of the dataset's: -1. to +1. 
    return (value + 1) * 6.25 + 0.51

def encode_down(value):
    return 14.0 - encode(value)

def start_weight(b, k, up):
    if (up and k <= b) or (not up and k >= b):
        return STAY_W
    return rng.uniform(0.0035, 0.0084)

input_layer = {}
for chan in train.chans:
    input_layer[chan] = thermometer(-1.0)

input_down_layer = {}
for chan in train.chans:
    input_down_layer[chan] = [gate(th) for th in DOWN_THRESH]

band_layer = {}
for chan in train.chans:
    band_layer[chan] = [gate(0.5) for i in range(25)]
    for i in range(25):
        snn.create_synapse(input_layer[chan][i], band_layer[chan][i], 1.0, delay=1)
        if i + 1 < 25:
            snn.create_synapse(input_layer[chan][i + 1], band_layer[chan][i], INH, delay=1)

predict_layer = {}
for chan in train.chans:
    predict_layer[chan] = [gate(PREDICT_THRESH) for i in range(25)]           # current len of each input/prediction layer: 25

predict_down_layer = {}
for chan in train.chans:
    predict_down_layer[chan] = [gate(PREDICT_THRESH) for i in range(25)]

for chan in train.chans:                              # within each chan because channel for A10 not predicting T12 for ex.
    for b in range(25):
        for k in range(25):
            snn.create_synapse(band_layer[chan][b], predict_layer[chan][k], start_weight(b, k, True), delay=1, stdp_enabled=True)
            snn.create_synapse(band_layer[chan][b], predict_down_layer[chan][k], start_weight(b, k, False), delay=1, stdp_enabled=True)

command_layer = {}
command_predict_layer = {}
command_predict_down_layer = {}
for row, chan in enumerate(train.chans):
    command_layer[chan] = {}
    command_predict_layer[chan] = {}
    command_predict_down_layer[chan] = {}
    for cmd in np.nonzero(train.commands[row].any(0))[0]:
        command_layer[chan][int(cmd)] = gate(0.5)
        command_predict_layer[chan][int(cmd)] = [snn.create_neuron(threshold=PREDICT_THRESH + CMD_W) for i in range(25)]
        command_predict_down_layer[chan][int(cmd)] = [snn.create_neuron(threshold=PREDICT_THRESH + CMD_W) for i in range(25)]

for chan in train.chans:
    for cmd, c in command_layer[chan].items():
        for k in range(25):
            up_p = command_predict_layer[chan][cmd][k]
            down_p = command_predict_down_layer[chan][cmd][k]
            snn.create_synapse(c, up_p, CMD_W, delay=2)
            snn.create_synapse(c, down_p, CMD_W, delay=2)
            for b in range(25):
                snn.create_synapse(band_layer[chan][b], up_p, start_weight(b, k, True), delay=1, stdp_enabled=True)
                snn.create_synapse(band_layer[chan][b], down_p, start_weight(b, k, False), delay=1, stdp_enabled=True)

for chan in train.chans:
    for c in command_layer[chan].values():
        for p in predict_layer[chan] + predict_down_layer[chan]:
            snn.create_synapse(c, p, INH, delay=2)

too_high = {}
too_low = {}                        # INPUT value lower than PREDICT
for chan in train.chans:
    too_high[chan] = [gate(0.5) for i in range(25)]
    too_low[chan] = [gate(0.5) for i in range(25)]

for chan in train.chans:
    for i in range(25):
        snn.create_synapse(input_layer[chan][i], too_high[chan][i], 1.0, delay=2)
        snn.create_synapse(input_down_layer[chan][i], too_low[chan][i], 1.0, delay=2)
        snn.create_synapse(predict_layer[chan][i], too_high[chan][i], INH, delay=1)
        snn.create_synapse(predict_down_layer[chan][i], too_low[chan][i], INH, delay=1)
        for cmd in command_predict_layer[chan]:
            snn.create_synapse(command_predict_layer[chan][cmd][i], too_high[chan][i], INH, delay=1)
            snn.create_synapse(command_predict_down_layer[chan][cmd][i], too_low[chan][i], INH, delay=1)

diff_accumulator = {}
anomaly_decision_MSL = snn.create_neuron(threshold=15.0)
anomaly_decision_SMAP = snn.create_neuron(threshold=15.0)       # per spacecraft (SMAP is different spacecraft than MSL)
for chan in train.chans:
    diff_accumulator[chan] = snn.create_neuron(threshold=50, leak=1, refractory_period=1)       # leak VERY much larger due to non-video
    for h in too_high[chan]:
        snn.create_synapse(h, diff_accumulator[chan], 1.0)
    for l in too_low[chan]:
        snn.create_synapse(l, diff_accumulator[chan], 1.0)

    if train.labels[chan]["craft"] == "SMAP":
        snn.create_synapse(diff_accumulator[chan], anomaly_decision_SMAP, 1.0)
    else:
        snn.create_synapse(diff_accumulator[chan], anomaly_decision_MSL, 1.0)