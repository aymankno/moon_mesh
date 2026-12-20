Ayman Aghel - Changelog for moon_mesh

### Initial commit - 12/9/2026              
This is the first entry for a new project I'm working on: moon_mesh. I was inspired to create moon_mesh after coming across NASA's [Telemanom](https://github.com/khundman/telemanom) dataset and corresponding paper. I realized that neuromorphic computation is extremely advantageous in space, as on-chip learning allows for increased raditation resistance, another thing the chip will be trained to resist, and possibly MAP, in the future! Lots to be excited about with this project. On this project, I chose to seperate the project into different files, in this case: mesh_init and mesh_train, and an upcoming implementation file yet to be named. In the init file, I took the labeled anomalies csv, turned it into a dict; something I could match to channels, and matched those channels to the dict (the labeled anomalies). I then started using SuperNeuroMAT and built thermometer and gate functions for neuron creation, and an encoder for normalizing the values; NASA values are -1 to 1 (min to max) but the neurons have a much different range. I then created an input and a band layer for future training, the input layer representing a less precise value (if value is 8, input shows AT LEAST 8) while band showing an exact value; likely going to be better for training (if value is 8, input says 8 EXACTLY). Then, created a predict layer for future model predictions of what input will be at timestep + 1. Did something similar for commands; a seperate layer for each command in the dataset (including different types of equipment) for the model to train on and have a dedicated prediction layer for. Then, created layers for too_high and too_low. For example, too_low would fire if input value was LOWER than predict. Each layer is a gate that Python directs certain neurons, commands to (a HUGE issue for future, Python reliance is not good for a neuromorphic project). Created accumulator for the hi/lo to feed to, spiking when total change is over designated thresh (currently 25). Kept a leak on it for now. When fired, anomaly is going to be counted (not coded yet, no implementation / test yet). In train, added teacher spikes from the init and saved to external file (trained_weights.npy). 

Notes: Python reliance pretty heavy in init, but shouldn't be an issue considering this a proof of concept; real implementation pure on-chip learning. 

Future changes/advancements: Add a test to evaluate potential issues with code, research to find a sandbox for lots of future changes (goals for project), additonal ways to confirm anomaly, like possinle seperate hi / lo accumulators? Possibly rate of change (1-10 over 1 vs 10 timesteps).

### Testing mechanism, final anomaly decision layer - 12/10/2026
Added a testing mechanism in new file 'mesh_test.py' comprised just of the test_model() function. Used python getattr function for function to have 'train' or 'test' input, then references the train and test definitions from earlier in code. Used this because I couldn't directly input dir to x.dir.y, had to use getattr. Testing mechanism references mesh_init for the network (same env) and used the saved weights 'trained_weights.npy' from mesh_train, although mesh_train is NOT imported. At end of test function, it prints the amount of times model fired as an anomaly; on mesh_init, added a final neuron to accumulate all accumulators 'anomaly_decision' a singular neuron. It prints the amount of times the final decision neuron spikes. Additionally, prints the amount of channels that fired, currently 81/81. Model currently showing lots of anomalies on training data (no anomalies).

Notes: A gate mechanism from the ac_superneuromat would be helpful. In real practice, gate could be locked until model creates a fix. For now, a gate mechanism could lock until a stable no-anomaly period? Also, definitely planning to increase the thresh of the final layer, perhaps also higher leak.

Future changes: Gate mechanism after sustained stability, increase thresh for final layer (perhaps others as well), and use both test & train to evaluate future steps.

### Model learns normal range, defaults staying same, batched test - 12/14/2026
Test results showed lots of false alarms (19,405 on test, 4,364 on train with no anomalies). With on-chip, model can now learn what a standard range of values are, and flag if it exceeds or doesn't meet it. I made this with new mirrored at most thermometers, input_down_layer and encode_down, and made matching down predict layers next to the at least ones for network to learn usual range per channel and per command. This means each channel learns noise tolerance with STDP; enhanced accuracy throughout standard noise! Also, set the default to stay-same (with start_weight and STAY_W) for levels it never saw during training to predict same as now instead of nothing. That is the biggest alarm I saw in troubleshooting; it predicted NOTHING (a big issue; HUGE too_low). I also made training in batches partly for CPU but mainly because I can now see the progress in prints. 

Notes: Maybe add an option to retrain at start of mesh_test; frequently run and then see error with mismatched weights. Like troubleshoot from the ac. Also, consider other methods from papers I read up on (not yet; future).

Future changes: Read the teleanoman paper to see if anythibg outlined in paper could be applied to an SNN (input layers). Tune acc thresh (current 50, prob smaller will be better like 10), add decision leak for per-spacecraft decisions to fire. 

### Learned windows & cross-channel features for on-chip learning - 12/15/2026
To enhance accuracy, I created a custom memory system out from a combination of papers on martixes & anomaly detection, particularly ["HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence" from IEEE ICDM](https://ieeexplore.ieee.org/document/1565683), credits added to the README! The system is a slight spin on the idea, with every pattern learned being saved as a memory of neurons and turned into a numerical value of the idxs, and then if within certain # it counts as close enough, I believe I saved it as within 3. This increased accuracy greatly, going to about 0.68 F1. Current windows are around 63 timesteps, planning to increase to see if accuracy will too. As of now, it flags abotu 10% of standard movement as an anomaly. Also, when re-adding command learning (removed while doing windows b/c wasn't sure how to approach) I considered a cross-channel feature in which model can learn that two channels are supposed to be correlated (were in training or STDP) and flag if not. The idea came from my thoughts on future anomaly fixing, like if both wheels on a rover are supposed to spin forwards on forward input, but they spin opposite directions. It did increase accuracy slightly, but I feel it would be a huge help in real deployment; the telemanom dataset just doesn't have as much correlation to it. Also, explored and considered future concepts for on-chip-learning, including brainstorming for plug-n-play without having any hand-wiring. For this project, I am trying to leverage STDP to the maximum potential unlike ac (aircraft_counter) so I try to eliminate as much hard-coding as posisble. For example, there are some channels, like all of the Ms, that the model has extreme difficulty with, and others with little to nothing to test on (no anomalies) thus causing false alarms. Not sure if this is simply artifact of dataset, or something I could look into. Although, I am concerned about over-fitting on testing data if I look into it!!
Will likely update in next changelog.

Notes: Add the inputs to a seperate file for on-chip learning, name TBD! Find other anomaly datasets for future testing on general capability of detecting anomalies with STDP. Explore how STDP on-chip learning can detect what is normal (training) before evaluating test.. how much data required in comparison to current dataset from Telemanom. Expieriement with window size!

Future changes: Test memory size to see what gives best accuracy, confirm not overfitting by using other anomaly datasets besides NASA (needs continuous sensors, though) and begin considering how plug-n-play can work with STDP.

### Expierimented with window sizes - 12/16/26
Tried adjusting stride, cap to improve accuracy of model. Increasing CAP to 2048 (12 bits) increased precision but decreased recall, F1 being near-identical. Added the data below for future reference. Determined that stride at 4 is optimal, smaller would likely not be good either (although untested) and that larger CAP increases precision but decrease recall. Very similar results, but opted for less bits for future deployment. Planning on a weight-based (importance) removing if the 1024 is filled rather than the last row, likely going to increase accuracy based on what I've seen.


NOTES: Run time is very long, upwards 30-45 minutes since training seperate each channel!

Window sizes, accuracy on TEST:

STRIDE 4, CAP 1024 (BEST): 

SMAP anomalies caught: 49/68
MSL anomalies caught: 24/36
Channels flagged: 67/81
Anomalies caught: 73/104
False alarms: 32
Precision 0.695  recall 0.702  F1 0.699
Normal time flagged: 9.7%

STRIDE 4, CAP 2048: 

SMAP anomalies caught: 47/68
MSL anomalies caught: 21/36
Channels flagged: 62/81
Anomalies caught: 68/104
False alarms: 22
Precision 0.756  recall 0.654  F1 0.701
Normal time flagged: 9.6%

STRIDE 6, CAP 1024:

SMAP anomalies caught: 44/68
MSL anomalies caught: 24/36
Channels flagged: 67/81
Anomalies caught: 68/104
False alarms: 41
Precision 0.624  recall 0.654  F1 0.638
Normal time flagged: 10.2%

STRIDE 2, CAP 1024:

SMAP anomalies caught: 52/68
MSL anomalies caught: 24/36
Channels flagged: 71/81
Anomalies caught: 76/104
False alarms: 61
Precision 0.555  recall 0.731  F1 0.631
Normal time flagged: 8.9%


Future changes: Change the network to remove less-important prototypes rather than the last one. Test with smaller stride (2?) and same CAP (1024).

### LRU for removing memories - 12/19/2026
Changed removed memories to be for memories that have gone unused for longest rather than current architecture making the 'oldest' entry added; the one added first (end of list). Changed to make the ones that have gone unused longest be replaced. For example, if the memory remmebered first by model is used very frequently, current architcecture would not remove it, old architecture would replace it, costing some accuracy. It was just a few lines to build a counter for evaluating what the Least Recently Used (LRU) was and the archtcture did not require any code in the actual replacing.. it translated well. 

NOTES: Model still does not beat JPL's 85% benchmark, not sure how else possible to improve, need to research. 

STATS with LEAST RECENTLY USED (LRU) feature:
SMAP anomalies caught: 48/68
MSL anomalies caught: 21/36
Channels flagged: 62/81
Anomalies caught: 69/104
False alarms: 19
Precision 0.784  recall 0.663  F1 0.719
Normal time flagged: 9.6%

Future changes: Possibly start working on model fixing by figuring out how to make a sandbox or insert noise. Maybe make radiation simulator (seperate project) to apply to this one with SuperNeuroMAT! Research as listed in notes other ways to improve model to catch up to JPL's 85%.