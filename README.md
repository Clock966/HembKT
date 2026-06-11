# -*- coding: UTF-8 -*-

# HembKT: Hyperbolic Embedding based Model for Knowledge Tracing

## Overview

HembKT implements the framework described in the paper "Enhancing Knowledge Tracing with Hyperbolic Embedding and Difficulty-Aware Geometric Constraint".

### Key Features

1. **Hyperbolic Question-Skill Graph Construction**
   - Constructs heterogeneous graph with questions and skills
   - Uses hyperbolic space for better hierarchical representation
   - Poincaré ball embedding for exponential volume

2. **Difficulty-Aware Geometric Constraint (DGC)**
   - Regulates question embedding placement based on difficulty
   - Enforces questions with similar difficulty to be close in hyperbolic space
   - Difficulty-induced distance margin mechanism

3. **Hyperbolic Graph Contrastive Learning (HGCL)**
   - Self-supervised pretraining on question-skill graphs
   - View construction through edge masking and skill replacement
   - InfoNCE loss in hyperbolic space

4. **Prediction Layer**
   - Models student knowledge state over time
   - Sequential encoding with transformers
   - Predicts students' future performance

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```bash
# Run with default HembKT model
python main.py --model_name HembKT --dataset assist09 --gpu 0

# With custom hyperparameters
python main.py --model_name HembKT --dataset assist09 --gpu 0 \
    --hyperbolic_dim 256 \
    --dgc_lambda 0.5 \
    --hgcl_lambda 0.5 \
    --tau 0.07 \
    --alpha_margin 1.0
```

### Datasets

HembKT is evaluated on three widely-used KT benchmarks:
- **ASSIST2009**: Real-world online tutoring system data
- **EdNet-KT1**: Large-scale learning platform data
- **EdNet-KT2**: Extended EdNet with recent logs

### Model Architecture

The model consists of four main components:

#### A. Hyperbolic Question-Skill Graph Construction
- Heterogeneous graph G = (V, E) where V = Q ∪ K (questions and skills)
- Two types of edges: question-skill associations and skill relations
- Hyperbolic GNN for hierarchical information aggregation
- Poincaré ball embedding with exponential volume property

#### B. Difficulty-Aware Geometric Constraint
- Empirical difficulty: d_q = 1 - (1/|S_q|) Σ r_s (inverse of correctness rate)
- Margin-based hinge loss: L_diff = Σ [β m_ij + (1-β)(m̃_ij) - d_H(z_q_i, z_q_j)]₊
- Difficulty-induced margin: m_ij = α * |d_q_i - d_q_j|
- Curvature-aware regularization to keep embeddings away from boundary

#### C. Hyperbolic Graph Contrastive Learning  
- View construction through data augmentation:
  - Edge masking: Randomly dropping question-skill edges
  - Skill replacement: Replacing skill nodes with semantically similar ones
- InfoNCE loss in hyperbolic space for self-supervised learning
- Preserves local structure awareness under augmentations

#### D. Prediction Layer
- Embedding matrix E_r for response information
- Tangent space projection: x_t = φ(Concat(log_Q(z_q_t), E_r(r_t)))
- Sequential encoder for modeling knowledge evolution
- Matching function for prediction: r̂_{t+1} = σ(W_p * [h_t || log_Q(z_{q_{t+1}})]) + b_p

### Loss Function

The total loss combines three components:

```
L = L_KT + λ_DGC * L_DGC + λ_HGCL * L_HGCL

where:
- L_KT: Standard knowledge tracing loss (binary cross-entropy)
- L_DGC: Difficulty-aware geometric constraint loss
- L_HGCL: Hyperbolic graph contrastive learning loss
```

### Parameters

Key hyperparameters:
- `hyperbolic_dim`: Dimension of hyperbolic embedding (default: 256)
- `dgc_lambda`: Weight for DGC loss (default: 0.5)
- `hgcl_lambda`: Weight for HGCL loss (default: 0.5)
- `tau`: Temperature for contrastive learning (default: 0.07)
- `alpha_margin`: Difficulty margin strength (default: 1.0)
- `eta_radius`: Target radius for curvature regularization (default: 0.1)

### Citation

If you find this work useful, please cite:

```
@article{hembkt,
  title={Enhancing Knowledge Tracing with Hyperbolic Embedding and Difficulty-Aware Geometric Constraint},
  year={2024}
}
```

### References

- Poincaré Embeddings for Learning Hierarchical Representations
- Hyperbolic Geometry of Complex Networks
- Knowledge Tracing: Modeling Student Learning and Forgetting
