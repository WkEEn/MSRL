# MSRL

<div align="center">

## Histopathology-Genomics Multi-modal Structural Representation Learning for Data-Efficient Precision Oncology

**ICLR 2026**

<p>
  <img src="https://img.shields.io/badge/Task-Precision%20Oncology-0f766e?style=for-the-badge" alt="Task Badge" />
  <img src="https://img.shields.io/badge/Modalities-WSI%20%2B%20Genomics-1d4ed8?style=for-the-badge" alt="Modalities Badge" />
  <img src="https://img.shields.io/badge/Core-Graph%20Structure%20Learning-7c3aed?style=for-the-badge" alt="Core Badge" />
</p>

<p>
  <img src="https://img.shields.io/badge/Pre--training-Pan--cancer%20Structural%20Learning-b45309?style=flat-square" alt="Pretraining Badge" />
  <img src="https://img.shields.io/badge/Fine--tuning-Dynamic%20Graph%20Construction-334155?style=flat-square" alt="Finetuning Badge" />
  <img src="https://img.shields.io/badge/Inference-WSI--only-15803d?style=flat-square" alt="Inference Badge" />
</p>

</div>

---

## 🧭 Overview

**MSRL** is a histopathology-genomics learning framework for **precision oncology under missing-modality inference**.  
The core setting addressed in this repository is the practical scenario where **whole-slide images (WSIs) are available at inference time while genomics data are missing or too expensive to acquire**.

Instead of reconstructing genomics purely from an individual case, MSRL introduces **case-level structural relevance** through **Graph Structure Learning (GSL)** and further exploits **authentic genomics information from diagnostically related training cases** during downstream learning.

The framework is developed from the paper:

> **Histopathology-Genomics Multi-modal Structural Representation Learning for Data-Efficient Precision Oncology**

---

## 📝 Abstract

Fusing histopathology images and genomics data with deep learning has significantly advanced precision oncology. However, genomics data are often unavailable in real clinical settings due to acquisition cost and complexity. Existing missing-modality solutions mainly reconstruct genomics from individual histopathology cases, while overlooking inter-case relationships and failing to exploit authentic genomics information available from diagnosed cases. MSRL addresses this limitation by pre-training a histopathology-genomics multi-modal representation graph with graph structure learning, and by dynamically constructing structural relevance during fine-tuning. In this way, the model leverages both prior inter-case associations and authentic genomics information to support inference from histopathology alone. According to the manuscript, MSRL is evaluated on TCGA cohorts across survival prediction, cancer grading, and gene mutation prediction, and shows clear advantages over prior missing-genomics generation methods while remaining competitive with full multi-modal fusion methods.

---

## 🔬 Motivation

Conventional multi-modal pathology-genomics methods typically assume that paired WSIs and genomics are both available at training and inference time. This assumption is often unrealistic.

Existing missing-modality approaches usually:

1. Reconstruct genomics from the current WSI only.
2. Ignore latent structural relevance among patients.
3. Discard authentic genomics information from diagnostically related training cases during inference.

MSRL is built on the following hypothesis:

- **Patient-level structural relations are informative.**
- **Real genomics data from relevant cases are more valuable than purely synthetic missing-modality surrogates.**

This repository implements that idea through a two-stage pipeline: **multi-modal structural pre-training** and **task-specific fine-tuning with dynamic graph construction**.

---

## 🧠 Method Summary

### 🧪 Stage I: Multi-modal Structural Representation Pre-training

Using pan-cancer TCGA cases with paired WSI and genomics data, MSRL:

- encodes histopathology and genomics into case-level representations,
- initializes modality-specific and fused sample graphs,
- applies **Graph Structure Learning** to refine inter-case relations, and
- trains the representation graph with self-supervised structural objectives.

The pre-training code is located in [pre_training](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\pre_training).

In the current codebase, this stage includes:

- an omics adaptor for grouped gene signatures,
- graph learners for modality-specific and fused graphs,
- graph encoders for representation propagation, and
- contrastive structural objectives over original and augmented graphs.

### 🧬 Stage II: Fine-tuning with Dynamic Structural Relevance

For downstream tasks, MSRL dynamically constructs graphs over:

- the current mini-batch cases, and
- buffered historical training cases with authentic multi-modal features.

This stage is designed to:

- support **WSI-only inference**,
- use authentic genomics information from related training cases as structural guidance, and
- improve downstream prediction through graph-aware case interaction.

The fine-tuning code is located in [fine_tuning](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\fine_tuning).

---

## 🗂️ Repository Structure

```text
MSRL/
├─ data_processing/
│  └─ construct_multi_graph.py
├─ pre_training/
│  ├─ main.py
│  ├─ model_fused.py
│  ├─ graph_learners.py
│  ├─ data_loader.py
│  ├─ augment.py
│  ├─ layers.py
│  ├─ params.py
│  └─ utils.py
├─ fine_tuning/
│  ├─ cltrain_whole_graph_survival_fused.py
│  ├─ CL_model_pre_survival_fused.py
│  ├─ graph_models.py
│  ├─ loader.py
│  ├─ slide_encoder.py
│  ├─ model_utils.py
│  ├─ utils.py
│  ├─ utils_survival.py
│  └─ pos_embed.py
└─ README.md
```

### Directory Roles

- **`data_processing/`**  
  Builds graph-ready features from RNA tables, pathway signatures, slide embeddings, and pretrained omics adaptors.

- **`pre_training/`**  
  Implements the structural self-supervised pre-training stage for pathology, genomics, and fused graphs.

- **`fine_tuning/`**  
  Implements downstream task training, including dynamic graph construction, WSI encoder adaptation, and survival-oriented optimization.

---

## ⚙️ Implemented Learning Components

This repository currently contains implementations corresponding to the paper-level pipeline:

- **Grouped genomics encoder**  
  Genomics features are divided into biologically meaningful groups and encoded with independent SNN-style blocks.

- **WSI encoder integration**  
  The fine-tuning stage integrates a slide encoder derived from the GigaPath ecosystem.

- **Graph Structure Learner**  
  Learns inter-case graph topology directly from node features rather than relying on a fixed prior adjacency.

- **Graph Encoder**  
  Refines case representations through graph propagation over learned structures.

- **Structural contrastive objectives**  
  Used in pre-training to align multi-modal structures and improve robustness under graph augmentation.

- **Task-specific fine-tuning**  
  Includes dynamic structural learning and survival prediction heads for downstream inference.

---

## 🧫 Datasets and Tasks

According to the manuscript, MSRL is evaluated on publicly available cancer cohorts, primarily from **TCGA**, and further validated on **CPTAC** for out-of-distribution generalization.

### 📚 Pre-training

- Large-scale pan-cancer histopathology-genomics dataset
- Case-level paired WSI and genomics representations

### 🎯 Downstream Tasks

- **Survival prediction**
- **Cancer grading / staging**
- **Gene mutation prediction**
- **HER2 status prediction**

### 📊 Reported Data Scale in the Paper

- **7,263 total cases**
- **TCGA-based pre-training and fine-tuning cohorts**
- **External CPTAC evaluation** for generalization analysis

---

## 🧩 Code-to-Method Mapping

### 🔹 Pre-training

- [main.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\pre_training\main.py)  
  Main training loop for structural pre-training.

- [model_fused.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\pre_training\model_fused.py)  
  Omics adaptor, graph encoders, and contrastive learning model.

- [graph_learners.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\pre_training\graph_learners.py)  
  Graph structure learner used to infer sample-level adjacency.

- [data_loader.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\pre_training\data_loader.py)  
  Loads pre-training features and initial graphs.

### 🔹 Fine-tuning

- [cltrain_whole_graph_survival_fused.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\fine_tuning\cltrain_whole_graph_survival_fused.py)  
  Downstream fine-tuning entry point for survival-oriented experiments.

- [CL_model_pre_survival_fused.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\fine_tuning\CL_model_pre_survival_fused.py)  
  Main downstream model integrating WSI encoding, omics adaptation, graph learning, and prediction heads.

- [loader.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\fine_tuning\loader.py)  
  Dataset and sampler definitions for WSI features and associated omics labels.

- [graph_models.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\fine_tuning\graph_models.py)  
  Graph learner and graph encoder modules used during downstream graph construction.

### 🔹 Data Processing

- [construct_multi_graph.py](D:\workplace\吴坤\BUAA\论文\my_paper\ICLR2026\github\MSRL\data_processing\construct_multi_graph.py)  
  Builds fused and omics feature files used by downstream training.

---

## 🖥️ Environment

The manuscript reports experiments under:

- **Python 3.9**
- **PyTorch 2.0**
- **CUDA 12.4**

From the current codebase, the following libraries are also involved:

- `torch`
- `torchvision`
- `numpy`
- `scipy`
- `scikit-learn`
- `dgl`
- `timm`
- `torchscale`
- `sksurv`
- `Pillow`
- `matplotlib`
- `munkres`

Depending on the exact downstream setup, additional environment preparation may be required.

---

## 📌 Usage Notes

This repository is organized as a **research codebase** corresponding to the paper implementation rather than a turnkey benchmark package.

Before running experiments, users should expect to adapt:

- dataset paths,
- pretrained checkpoint locations,
- processed feature file paths,
- distributed training configuration, and
- cohort-specific CSV metadata.

The current code assumes pre-extracted WSI patch features and processed genomics inputs.

---

## 📖 Citation

If you find this repository useful in your research, please cite the corresponding paper.

```bibtex
@inproceedings{wu2026msrl,
  title={Histopathology-Genomics Multi-modal Structural Representation Learning for Data-Efficient Precision Oncology},
  author={Kun Wu and Zhiguo Jiang and Xinyu Zhu and Jun Shi and Yushan Zheng},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```

---

## 🙏 Acknowledgement

This repository accompanies the MSRL paper and is intended to support reproducible research in **missing-modality multi-modal learning**, **graph structure learning**, and **computational pathology**.
