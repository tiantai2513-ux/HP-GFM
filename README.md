# HP-GFM

This repository provides the implementation of **HP-GFM: Hyper-level Prototype-based Text-Free Graph Foundation Model**.

HP-GFM is designed for cross-domain few-shot node classification in text-free graph/hypergraph settings. The implementation includes hypergraph construction, hypergraph neural network layers, source-domain pre-training, and target-domain few-shot evaluation.

## Repository Structure

```text
HP-GFM/
├── downprompt.py
├── gcnlayers.py
├── hgnn.py
├── load_data.py
├── preprompt.py
├── train.py
├── test.py
├── requirements.txt
├── INSTALL.md
└── README.md
```

## Environment

The main environment used for experiments is based on Python 3.10, PyTorch, PyTorch Geometric, and DHG.

Install the basic dependencies with:

```bash
pip install -r requirements.txt
```

For CUDA-enabled PyTorch Geometric dependencies, please install the wheel versions compatible with your local PyTorch and CUDA versions.

## Training

Run source-domain pre-training with:

```bash
python train.py
```

## Testing

Run target-domain few-shot evaluation with:

```bash
python test.py
```

Before running experiments, please check the data paths and dataset settings in the scripts and make sure the processed datasets are placed in the expected directories.

## Data and Code Availability

The source code and processed data supporting this study are released for research reproducibility. If processed data files are not included in this repository due to size constraints, they should be placed under the corresponding data directory before running the scripts.

## Citation

If you use this repository, please cite the corresponding paper after publication.

## License

This repository is released for academic research purposes.
