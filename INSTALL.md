# Installation Guide

## 1. Create a Conda Environment

```bash
conda create -n HPGFM python=3.10 -y
conda activate HPGFM
```

## 2. Install PyTorch

The experiments were prepared with PyTorch 1.13.1. Please install the PyTorch version compatible with your CUDA environment.

For example:

```bash
pip install torch==1.13.1
```

If you need GPU support, install the CUDA-compatible wheel from the official PyTorch website.

## 3. Install Other Dependencies

```bash
pip install -r requirements.txt
```

## 4. Install PyTorch Geometric Dependencies

PyTorch Geometric packages should match your PyTorch and CUDA versions. If direct installation fails, install the corresponding wheels from the PyTorch Geometric wheel index.

Core packages used by this project include:

```text
torch-geometric
torch-scatter
```

## 5. Verify the Installation

```bash
python -c "import torch, dhg, torch_geometric, torch_scatter; print(torch.__version__)"
```

## 6. Run Experiments

```bash
python train.py
python test.py
```
