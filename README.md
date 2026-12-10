12/7/2026 - Ayman Aghel               
moon_mesh

Neuromorphic system designed with SuperNeuroMAT for autonmous anomaly detection and repairing with ultra-low energy on the moon. Currently, project is intended to recieve sensor inputs from any device, utilize on-chip learning with STDP to identify what 'normal' reactions to commands and general normal sensor input is, and then correctly identify anomalies. Additionally, future plans for the project include autonomous fixing/temporary fixes, likely to be conducted in a virtual sandbox. Fixed options for fixes, including diverting power and reboot for example, could be connected to decisions the network can make. I anticipate many more applications as the project develops. Project designed for NASA's Moon Base Challenge, although concept is very fluctuant and the system could theoretically be used for any device with an adequate amount of sensors.

mesh_init - neurons initialization & env, static var        
mesh_train - training network, df initialization              

Check out the [CHANGELOG](./CHANGELOG.md) now!

CREDITS:

[DATASET](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)

```bibtex
@inproceedings{
  title={Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding},
  author={Hundman, Kyle and Constantinou, Valentino and Laporte, Christopher and Colwell, Ian and Soderstrom, Tom},
  journal={arXiv preprint arXiv:1802.04431},
  year={2018}
}

