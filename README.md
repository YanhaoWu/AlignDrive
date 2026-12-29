<div align="center">

<img src="figure/AlignDrive-banner.png" alt="AlignDrive logo" width="640">

### AlignDrive: Aligned Lateral-Longitudinal Planning<br>for End-to-End Autonomous Driving

**NeurIPS 2026**

Yanhao Wu<sup>1,2,*</sup>, Haoyang Zhang<sup>2,‡</sup>, Fei He<sup>2</sup>, Rui Wu<sup>2</sup>,<br>
Yanhu Shan<sup>2</sup>, Congpei Qiu<sup>1</sup>, Liang Gao<sup>1</sup>, Wei Ke<sup>1</sup>, Tong Zhang<sup>3,†</sup>

<sup>1</sup> School of Software Engineering, XJTU &nbsp;
<sup>2</sup> Horizon Robotics<br>
<sup>3</sup> University of Chinese Academy of Sciences

<sup>*</sup> Work done during internship at Horizon Robotics.<br>
<sup>†</sup> Corresponding author. &nbsp; <sup>‡</sup> Project leader.

[![Project Page](https://img.shields.io/badge/Project_Page-AlignDrive-blue)](https://yanhaowu.github.io/AlignDrive/)&nbsp;
[![Paper](https://img.shields.io/badge/Paper-arXiv-blue)](https://arxiv.org/pdf/2601.01762)

<a href="#getting-started"><strong>Getting Started</strong></a> &nbsp;|&nbsp;
<a href="#training"><strong>Training</strong></a> &nbsp;|&nbsp;
<a href="#evaluation"><strong>Evaluation</strong></a> &nbsp;|&nbsp;
<a href="#visualization"><strong>Visualization</strong></a> &nbsp;|&nbsp;
<a href="#contact"><strong>Contact</strong></a>

</div>

---

<a id="overview"></a>

## 🌟 What is AlignDrive?

We develop an end-to-end driving framework, **AlignDrive**, that **tightly couples lateral and longitudinal planning** and enables effective **planning-oriented data augmentation**. AlignDrive:

- Demonstrates comprehensive capability in handling diverse driving scenarios.
- Exhibits superior longitudinal planning in challenging, safety-critical situations.
- Demonstrates superior lateral planning and obstacle avoidance performance.
- Outperforms the baseline that performs independent lateral and longitudinal planning.

<a id="results"></a>

## 📊 Reference Results

**Table 1: Closed-loop results of planning in Bench2Drive.** Bold and underlined numbers indicate the best performance within each expert group.

| Method | Driving Score (↑) | SR (%) (↑) | Driving Efficiency (↑) | Comfort (↑) |
| --- | --- | --- | --- | --- |
| **Expert: PDM-Lite ** | | | | |
| SpaceDrive | 78.02 | 55.11 | - | - |
| SimLingo  | **<ins>86.02</ins>** | **<ins>67.27</ins>** | **<ins>259.23</ins>** | **<ins>33.67</ins>** |
| **Expert: Think2Drive ** | | | | |
| VAD  | 42.35 | 15.00 | 157.94 | 46.01 |
| SparseDrive  | 44.54 | 16.71 | 170.21 | **<ins>48.63</ins>** |
| DriveTransformer  | 63.46 | 35.01 | 100.64 | 20.78 |
| Hydra-NeXt  | 73.86 | 50.00 | 197.76 | 20.68 |
| HiP-AD | 86.77 | 69.09 | 203.12 | 19.36 |
| AlignDrive (Ours) | **<ins>89.07</ins>** | **<ins>73.18</ins>** | **<ins>212.07</ins>** | 16.86 |

### Pretrained checkpoints

| Checkpoint | Download | Inference configuration | Neck | Map attention in the final stage |
| --- | --- | --- | --- | --- |
| Paper Model | [AlignDrive_weights.pth](https://drive.google.com/file/d/1Z91nzvlXuyzKPjxyViKjjfYOpq7RbU6t/view?usp=drive_link) | [Paper config](projects_sp/configs/inference/aligndrive_sota_inference.py) | FPN | Flash Attention |
| Official Release | [AlignDrive_Release.pth](https://drive.google.com/file/d/1r5YSRtGoMkBL7PQLTllZhJe4JSz6h9Xs/view?usp=sharing) | [Default config](projects_sp/configs/inference/aligndrive_inference.py) | PAFPN | Non-Flash Attention |

We observed training instability when using Flash Attention in the map head.
For the Official Release, we switched to non-Flash attention in the map head
during the final training stage. The two models also use different necks (FPN
and PAFPN), so use the inference configuration listed for each checkpoint
to avoid parameter mismatches.

### Official Release Results on Bench2Drive

We evaluated the Official Release checkpoint three times on all 220 routes.
Its peak Driving Score (89.14) and peak Success Rate (74.09%) both exceed the
corresponding paper results (89.07 and 73.18%).
The highest Driving Score came from run 3 and the highest success rate from run 1.

| Run | Successful routes | Driving Score ↑ | Success Rate (%) ↑ |
| --- | ---: | ---: | ---: |
| 1 | 163 / 220 | 88.36 | **74.09** |
| 2 | 156 / 220 | 87.56 | 70.91 |
| 3 | 159 / 220 | **89.14** | 72.27 |
| **Mean** | 159.33 / 220 | **88.35** | **72.42** |
| Best per metric | 163 / 220 | 89.14 | 74.09 |

**Training details.** We trained the Official Release model on 32 NVIDIA L20 GPUs
with a global batch size of 256 (8 samples per GPU). We used six longitudinal
modes and exported the model weights at iteration 11,004.

<a id="quick-start"></a>

## Getting started

1. [Installation](doc/INSTALL.md)
2. [Data Preparation](#data-preparation)
3. [Training](doc/TRAINING.md)
4. [Evaluation](doc/EVALUATION.md)
5. [Visualization](doc/VISUALIZATION.md)

### Installation

Follow [INSTALL.md](doc/INSTALL.md): [Training](doc/INSTALL.md#training-installation),
[CARLA](doc/INSTALL.md#carla-installation), and
[Visualization](doc/INSTALL.md#visualization-installation).

Tested on **RTX 4090** and **NVIDIA L20** only.

### Data Preparation

#### 1. Bench2Drive Download

Download the **Base** dataset, Town maps, and official train/validation split
from [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), following the
[official data preparation guide](https://github.com/Thinklab-SJTU/Bench2DriveZoo/blob/uniad/vad/docs/DATA_PREP.md).
See [dataset layout and paths](tools/data_converter/README.md#dataset-download).

#### 2. Data Preprocessing

Generate perception metadata and planning waypoints together:

```bash
bash scripts/prepare_data.sh /path/to/Bench2Drive
```

See [Data Preprocessing](tools/data_converter/README.md) for output files and options.

#### 3. K-Means Anchors

Prepare detection, map, and multi-granularity planning anchors:

```bash
bash scripts/prepare_anchors.sh
```

Existing bundled anchors are reused; missing files are generated from the training
metadata and waypoints. Use `--overwrite` to regenerate all three. See
[Anchor Generation](tools/kmeans_b2d/README.md) for details.

### Training

Train the three stages in order with the default configurations.

Our default multi-node setup uses **32 GPUs (4 nodes × 8 GPUs per node)**.
The commands below run on a single node with 8 GPUs unless you configure additional nodes.
Set `CUDA_VISIBLE_DEVICES` to the local GPU IDs you want to use and `GPUS` to
the number of selected GPUs per node.

For multi-node training, set `NNODES` to the number of machines and run each
stage on every node with a unique `NODE_RANK` (0–3 for 4 nodes). Use the same
`MASTER_ADDR` (the IP address of node 0) and `MASTER_PORT` on all nodes.

**Stage 1: Perception**

```bash
bash scripts/train.sh perception --checkpoint ckpt/resnet50-19c8e357.pth
```

**Stage 2: Spatial**

```bash
bash scripts/train.sh spatial --checkpoint work_dirs/perception/last.pth
```

**Stage 3: Longitudinal Planning**

```bash
bash scripts/train.sh lon --checkpoint work_dirs/spatial/last.pth
```

The final checkpoint is `work_dirs/aligndrive/last.pth`. See [Training](doc/TRAINING.md).

### Evaluation

**1. Bench2Drive Simulation**

```bash
bash scripts/evaluate.sh --checkpoint work_dirs/aligndrive/last.pth
```

For the Official Release checkpoint, use the default configuration:

```bash
bash scripts/evaluate.sh --checkpoint ckpt/AlignDrive_Release.pth
```

For the paper checkpoint, select the matching configuration explicitly:

```bash
bash scripts/evaluate.sh \
  --checkpoint ckpt/AlignDrive_weights.pth \
  --config projects_sp/configs/inference/aligndrive_sota_inference.py
```

Use a separate output directory for each run to avoid resuming an earlier
evaluation. For example, append `--project_name Release_1` to the command
and merge results from `output/AlignDrive/Release_1_full/result`.

**2. Merge and View Results**

```bash
python3 carla_tools/merge.py output/AlignDrive/AlignDrive_full/result
```

If you set `--project_name`, replace `AlignDrive_full` with your run's directory name. See [Evaluation](doc/EVALUATION.md)
and [Simulation Process Management](doc/SIMULATION.md) for details.

<a id="visualization"></a>

## 🎬 Visualization

```bash
bash scripts/visualize.sh /path/to/saved_scene
```

See [Visualization](doc/VISUALIZATION.md) for input formats, rendering options, and outputs.

<a id="todo"></a>

## 🧩 To-Do List

- [x] Bench2Drive Version
- [ ] Navsim Version

<a id="contact"></a>

## 📬 Contact

For questions or collaboration, please contact:

📧 **[wuyanhao@stu.xjtu.edu.cn](mailto:wuyanhao@stu.xjtu.edu.cn)**

When reporting a problem, include your GPU model, driver / CUDA / PyTorch versions, launch command, configuration, checkpoint checksum, and relevant logs. Remove credentials and private data paths before sharing.

## Acknowledgement

We thank the authors and communities of OpenMMLab, SparseDrive, CARLA, and Bench2Drive for their code and tools.

## Citation

If you find AlignDrive useful, please consider starring this repository and citing our work:

```bibtex
@article{wu2026aligndrive,
  title={AlignDrive: Aligned Lateral-Longitudinal Planning for End-to-End Autonomous Driving},
  author={Wu, Yanhao and Zhang, Haoyang and He, Fei and Wu, Rui and Shan, Yanhu and Qiu, Congpei and Gao, Liang and Ke, Wei and Zhang, Tong},
  journal={arXiv preprint arXiv:2601.01762},
  year={2026}
}
```

## License

See the root [LICENSE](LICENSE). Third-party code retains its own notices and licenses, including
[leaderboard/LICENSE](leaderboard/LICENSE) and [scenario_runner/LICENSE](scenario_runner/LICENSE).
The root MIT license does not replace third-party terms or authorize redistribution
of datasets, anchors, simulator assets, or checkpoints. Review the corresponding
notices before redistributing those materials.
