# Graph Neural ODEs with Attention-Based Diffusion

A PyTorch implementation of **Graph Neural Ordinary Differential Equations** (Graph Neural ODEs) for semi-supervised node classification. The model treats message passing as a continuous diffusion process on graphs, solving an ODE over learned node representations using attention mechanisms, Laplacian diffusion, and optional graph rewiring strategies.

## Architecture Overview

The core idea: instead of stacking discrete GNN layers, node features evolve continuously through an ODE defined on the graph structure. An ODE solver (e.g., `dopri5`) integrates node embeddings from time `t=0` to `t=T`, where `T` is a learnable or fixed integration time.

```
Input Features
      |
  [Encoder MLP]            (linear projection, optional MLP layers)
      |
  [ODE Block]              (continuous-time message passing)
  |   - Attention/Laplacian/GAT diffusion function
  |   - Solver: dopri5, rk4, adaptive_heun, etc.
  |   - Optional: adjoint method for memory-efficient backprop
      |
  [Decoder Linear]         (node classification head)
      |
  Class Predictions
```

### ODE Blocks

| Block | Class | Description |
|-------|-------|-------------|
| `attention` | `AttODEblock` | Transformer-style attention diffusion |
| `hard_attention` | `HardAttODEblock` | Sparse hard attention with sampling |
| `rewire_attention` | `RewireAttODEblock` | Dynamic graph rewiring during integration |
| `constant` | `ConstantODEblock` | Fixed adjacency diffusion |
| `mixed` | `MixedODEblock` | Combination of approaches |

### Diffusion Functions

| Function | Class | Description |
|----------|-------|-------------|
| `laplacian` | `LaplacianODEFunc` | Graph Laplacian diffusion (default) |
| `GAT` | `ODEFuncAtt` | GAT-style attention |
| `transformer` | `ODEFuncTransformerAtt` | Multi-head transformer attention |

### Attention Types

Configured via `attention_type`: `scaled_dot`, `cosine_sim`, `exp_kernel`, `pearson`.

## Supported Datasets

| Dataset | Type | Nodes | Features | Classes |
|---------|------|-------|----------|---------|
| **Cora** | Citation | 2,708 | 1,433 | 7 |
| **Citeseer** | Citation | 3,327 | 3,703 | 6 |
| **Pubmed** | Citation | 19,717 | 500 | 3 |
| **CoauthorCS** | Co-authorship | 18,333 | 6,805 | 15 |
| **Computers** | Amazon co-purchase | 13,752 | 767 | 10 |
| **Photo** | Amazon co-purchase | 7,650 | 745 | 8 |
| **ogbn-arxiv** | Citation (OGB) | 169,343 | 128 | 40 |

Heterophilic datasets (`cornell`, `texas`, `wisconsin`, `chameleon`, `squirrel`, `film`) are also supported.

## Project Structure

```
GNN/
├── GNN.py                          # Main GNN model (BaseGNN + ODE block)
├── GNN_early.py                    # GNN with early stopping on ODE integration
├── GNN_KNN.py                      # GNN with KNN graph construction
├── GNN_KNN_early.py                # GNN + KNN + early stopping
├── run_gnn.py                      # Training/evaluation entry point
├── base_classes.py                 # BaseGNN, ODEblock, ODEFunc base classes
├── model_configurations.py         # Block and function registry
│
├── block_constant.py               # Constant adjacency ODE block
├── block_mixed.py                  # Mixed ODE block
├── block_transformer_attention.py  # Attention-based ODE block
├── block_transformer_hard_attention.py  # Hard attention ODE block
├── block_transformer_rewiring.py   # Dynamic rewiring ODE block
│
├── function_laplacian_diffusion.py # Laplacian diffusion ODE function
├── function_GAT_attention.py       # GAT attention ODE function
├── function_transformer_attention.py # Transformer attention ODE function
│
├── data.py                         # Dataset loading and preprocessing
├── graph_rewiring.py               # Graph rewiring strategies (GDC, two-hop, KNN)
├── distances_kNN.py                # Distance-based KNN graph construction
├── hyperbolic_distances.py         # Hyperbolic space distance computation
├── deepwalk_embeddings.py          # DeepWalk positional encodings
│
├── mutual.py                       # Training/testing loops, optimizer setup
├── utils.py                        # Utilities (normalization, metrics, sparse ops)
├── regularized_ODE_function.py     # ODE regularization (kinetic energy, Jacobian)
├── early_stop_solver.py            # Early stopping ODE solver
│
├── configs/
│   ├── base.yaml                   # Default hyperparameters
│   ├── cora.yaml                   # Cora-specific overrides
│   ├── citeseer.yaml               # Citeseer-specific overrides
│   ├── pubmed.yaml                 # Pubmed-specific overrides
│   ├── generic.yaml                # Generic config template
│   └── dataset_params.py           # Hardcoded parameter dictionaries
│
├── gui.py                          # Tkinter GUI for training (WIP)
├── graph_reconstruction.html       # Graph visualization (vis.js)
├── edge_reconstruction_data.csv    # Edge reconstruction analysis data
├── Final_Project_No_Noise_Version.ipynb  # Experiment notebook
│
├── data/                           # Downloaded datasets (auto-populated)
├── logging/                        # Training logs and plots
├── lib/                            # Frontend libraries (vis.js, tom-select)
└── req.txt                         # Python dependencies
```

## Installation

```bash
# Clone and enter the project
git clone <repo-url> && cd GNN

# Create a virtual environment
python -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r req.txt
```

**Requirements**: Python 3.9+, PyTorch 2.5+, PyTorch Geometric 2.6+, torchdiffeq, pykeops, OGB.

## Usage

### YAML Config (Recommended)

Configs cascade: `base.yaml` -> dataset-specific YAML -> CLI overrides.

```bash
# Train on Cora with default config
python run_gnn.py --dataset Cora

# Train on Pubmed with adjoint method
python run_gnn.py --dataset Pubmed --adjoint --time 13 --max_nfe 3000
```

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--dataset` | `Cora` | Dataset name |
| `--block` | `attention` | ODE block type |
| `--function` | `laplacian` | Diffusion function |
| `--time` | `10` | ODE integration time T |
| `--method` | `dopri5` | ODE solver method |
| `--hidden_dim` | `64` | Hidden dimension |
| `--heads` | `4` | Number of attention heads |
| `--attention_type` | `scaled_dot` | Attention similarity function |
| `--lr` | `0.006` | Learning rate |
| `--dropout` | `0.4` | Dropout rate |
| `--max_nfe` | `5000` | Max number of function evaluations |
| `--adjoint` | `false` | Use adjoint method (saves memory) |
| `--rewiring` | `null` | Graph rewiring: `two_hop`, `gdc`, `pos_enc_knn` |
| `--use_labels` | `true` | Label propagation during training |

### ODE Regularization

Control training dynamics with regularization terms:

```bash
python run_gnn.py --dataset Cora --kinetic_energy 0.1 --jacobian_norm2 0.01
```

Available: `kinetic_energy`, `jacobian_norm2`, `total_deriv`, `directional_penalty`.

## Enhancement Roadmap

### High Priority

- [ ] **Modernize config system**: Unify `dataset_params.py`, `best_params_dict` in `run_gnn.py`, and YAML configs into a single source of truth. Currently three places define the same parameters.
- [ ] **Add proper CLI entrypoint**: Replace the argparse-heavy `run_gnn.py` with a clean CLI that loads YAML configs and allows overrides (`python -m gnn train --config configs/cora.yaml --lr 0.01`).
- [ ] **Logging and experiment tracking**: Replace print statements and manual `.txt`/`.png` logging with a proper framework (Weights & Biases, MLflow, or at minimum TensorBoard).
- [ ] **Reproducibility**: Add seed management across all random sources (Python, NumPy, PyTorch, CUDA). Current seed is partially hardcoded (12345 in `data.py`).

### Medium Priority

- [ ] **Package structure**: Convert flat file layout to a proper Python package (`gnn/models/`, `gnn/data/`, `gnn/configs/`, etc.) with `pyproject.toml`.
- [ ] **Testing**: Add unit tests for ODE blocks, attention functions, and data loading. No tests exist currently.
- [ ] **GUI completion**: The `gui.py` Tkinter app uses mock data -- wire it to the actual training pipeline.
- [ ] **Type hints**: Add type annotations to core modules (`base_classes.py`, `GNN.py`, `data.py`).
- [ ] **DeepWalk integration**: `deepwalk_gen.sh` and `deepwalk_embeddings.py` exist but aren't integrated into the YAML config flow.

### Low Priority

- [ ] **Multi-GPU support**: Current config has `gpus` parameter but no distributed training implementation.
- [ ] **Graph visualization**: Improve `graph_reconstruction.html` with interactive parameter controls tied to the model.
- [ ] **Benchmarking script**: Automated benchmark across all datasets with result aggregation and confidence intervals (the `mean_confidence_interval` utility already exists).
- [ ] **Docker**: Containerize for reproducible environments, especially given the `pykeops`/`numba` JIT dependencies.

## References

This implementation builds on the GRAND (Graph Neural Diffusion) family of methods. Key references:

- Chamberlain et al., "GRAND: Graph Neural Diffusion" (ICML 2021)
- Chamberlain et al., "Beltrami Flow and Neural Diffusion on Graphs" (NeurIPS 2021)

## License

TBD
