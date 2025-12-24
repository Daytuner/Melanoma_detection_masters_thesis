# Technical Implementation Details & Mathematical Formulation

**Project:** "Lightweight and Interpretable: An Attention-Guided Deep Learning Framework for Melanoma Detection"

---

## 1. Attention Mechanism (CBAM) Formulation

The **Convolutional Block Attention Module (CBAM)** sequentially applies Channel Attention and Spatial Attention. Given an intermediate feature map $\mathbf{F} \in \mathbb{R}^{C \times H \times W}$:

$$ \mathbf{F}' = \mathbf{M}_c(\mathbf{F}) \otimes \mathbf{F} $$
$$ \mathbf{F}'' = \mathbf{M}_s(\mathbf{F}') \otimes \mathbf{F}' $$

Where $\otimes$ denotes element-wise multiplication.

### 1.1. Channel Attention ($\mathbf{M}_c$)
Prioritizes *what* features are important (e.g., boundaries, texture) by exploiting inter-channel relationships.

**Mathematical Definition:**
$$ \mathbf{M}_c(\mathbf{F}) = \sigma(MLP(AvgPool(\mathbf{F})) + MLP(MaxPool(\mathbf{F}))) $$

Where:
- $AvgPool(\mathbf{F})$ and $MaxPool(\mathbf{F})$ aggregate spatial information ($H \times W$) into descriptor vectors $\in \mathbb{R}^{C \times 1 \times 1}$.
- $MLP$ is a shared multi-layer perceptron with one hidden layer ($W_0 \in \mathbb{R}^{C/r \times C}, W_1 \in \mathbb{R}^{C \times C/r}$).
- $\sigma$ is the Sigmoid activation function.

**Code implementation (`src/model.py`):**
```python
# Shared MLP
self.mlp = nn.Sequential(
    nn.Linear(in_channels, reduced_channels, bias=False),
    nn.ReLU(inplace=True),
    nn.Linear(reduced_channels, in_channels, bias=False)
)
# Forward
avg_out = self.mlp(self.avg_pool(x).view(B, C))
max_out = self.mlp(self.max_pool(x).view(B, C))
attention = self.sigmoid(avg_out + max_out)
```

### 1.2. Spatial Attention ($\mathbf{M}_s$)
Prioritizes *where* features are important (e.g., the lesion core vs. skin).

**Mathematical Definition:**
$$ \mathbf{M}_s(\mathbf{F}) = \sigma(f^{7 \times 7}([AvgPool(\mathbf{F}); MaxPool(\mathbf{F})])) $$

Where:
- Pooling is applied across the channel dimension $\rightarrow \mathbb{R}^{1 \times H \times W}$.
- $[;]$ denotes concatenation along the channel axis.
- $f^{7 \times 7}$ is a convolution operation with filter size $7 \times 7$.

**Code implementation (`src/model.py`):**
```python
# Channel-wise pooling
avg_out = torch.mean(x, dim=1, keepdim=True)
max_out, _ = torch.max(x, dim=1, keepdim=True)
# Concat & Conv
concat = torch.cat([avg_out, max_out], dim=1)
attention = self.sigmoid(self.conv(concat))
```

---

## 2. Handling Class Imbalance

The HAM10000 dataset is heavily skewed:
- **Major class (nv):** ~67% of data
- **Minor class (df):** ~1.1% of data

### 2.1. Frequency-Based Weighting
We use **Inverse Class Frequency** to calculate the probability of sampling each class.

$$ W_c = \frac{N}{C \times N_c} $$

Where:
- $N$ = Total samples (10,015)
- $C$ = Number of classes (7)
- $N_c$ = Count of samples for class $c$

This ensures that the expected number of samples for each class in a batch is uniform ($BatchSize / 7$).

### 2.2. Weighted Random Sampler
In `src/dataset.py`, we assign a weight to *every individual sample* $i$:

$$ w_i = W_{label(i)} $$

The `WeightedRandomSampler` draws indices with probability:
$$ P(i) = \frac{w_i}{\sum_{j} w_j} $$

This guarantees that every training batch contains a balanced representation of rare and common lesions without over-sampling the majority class.

---

## 3. Explainability Integration (Grad-CAM)

We use **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize decision regions.

### 3.1. Gradient Calculation
To find the importance $\alpha_k^c$ of feature map $k$ for class $c$, we compute the gradient of the score $y^c$ with respect to the feature map $A^k$:

$$ \alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k} $$

This is implemented via **hooks** in PyTorch to capture gradients during backpropagation.

### 3.2. Linear Combination & ReLU
The heatmap $L_{Grad-CAM}^c$ is a weighted combination of feature maps, followed by ReLU to keep only positive influences:

$$ L_{Grad-CAM}^c = ReLU\left(\sum_k \alpha_k^c A^k\right) $$

**Code implementation (`src/utils.py`):**
```python
# Compute weights (global average pooling of gradients)
weights = self.gradients.mean(dim=(2, 3), keepdim=True)

# Weighted combination
cam = (weights * self.activations).sum(dim=1, keepdim=True)

# ReLU (keep only features that positively contribute to class)
cam = F.relu(cam)
```

By resizing this $7 \times 7$ heatmap to $224 \times 224$ and overlaying it, we can verify if the model is looking at the lesion (correct behavior) or artifacts like ruler marks/hair (bias).

---

## 4. MobileNetV3 + CBAM Integration Strategy

We inject the CBAM module specifically at the **bottleneck**:

1.  **MobileNet Feature Extractor**: Reduces $224 \times 224 \times 3 \rightarrow 7 \times 7 \times 576$.
2.  **CBAM Injection**: Refines the tensor $\rightarrow 7 \times 7 \times 576$ using learnt attention weights.
3.  **Global Pooling**: Reduces spatial dimensions $\rightarrow 1 \times 1 \times 576$.
4.  **Classifier Head**: Projects $\rightarrow 128 \rightarrow 7$ Classes.

This placement allows the Attention module to refine the high-level semantic features right before the classification decision is made.
