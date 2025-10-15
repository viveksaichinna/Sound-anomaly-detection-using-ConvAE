# Fan Sound Anomaly Detection (MIMII Dataset)

An **unsupervised sound anomaly detection system** built using a **Convolutional Autoencoder (ConvAE)** trained on the **MIMII Fan dataset**.
The model learns to reconstruct *normal* fan sounds — deviations from normal reconstruction patterns indicate potential machine faults.

---

## Project Overview

| Stage           | Description                                                                                      |
| :-------------- | :----------------------------------------------------------------------------------------------- |
| **Dataset**     | MIMII Fan Sounds (id_02 subset) — 16 kHz WAV recordings of normal and abnormal fan operations    |
| **Goal**        | Detect abnormal fan sounds using unsupervised learning                                           |
| **Approach**    | Train a Convolutional Autoencoder on only normal data; use reconstruction error as anomaly score |
| **Framework**   | PyTorch, Librosa, NumPy, Scikit-learn                                                            |
| **Environment** | Python 3.13+, CUDA (optional)                                                                    |

---

## Pipeline Architecture

```
WAV files
   → Pre-emphasis & resampling (16 kHz)
   → PCEN Log-Mel Spectrogram (128 mel bands)
   → Segmenting (2 s windows, 50% overlap)
   → ConvAE Training (MSE reconstruction loss)
   → Scoring via reconstruction error
   → Threshold optimization → Precision / Recall / F1 / AUC
```

---

## Key Components

### Feature Extraction

* **128-band Log-Mel or PCEN features** (`hop_length = 256`)
* **Pre-emphasis:** 0.97
* Optional **RMS normalization**
* **Low-energy frame trimming**

### Segmentation

* **2-second overlapping windows**
* **“Reflect” padding** to preserve ends
* **Energy-based filtering** of silent segments

### Convolutional Autoencoder

```python
import torch
import torch.nn as nn

class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.BatchNorm2d(16), nn.LeakyReLU(0.1),
            nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(0.1),
            nn.MaxPool2d(2), nn.Dropout(0.2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.1)
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64,32,2,stride=2), nn.BatchNorm2d(32), nn.LeakyReLU(0.1),
            nn.ConvTranspose2d(32,16,2,stride=2), nn.BatchNorm2d(16), nn.LeakyReLU(0.1),
            nn.Conv2d(16,1,3,padding=1)
        )

    def forward(self, x):
        return self.dec(self.enc(x))
```

---

## Training Configuration

| Parameter          | Value                                              |
| :----------------- | :------------------------------------------------- |
| **Optimizer**      | Adam (`lr = 1e-3`, `weight_decay = 1e-5`)          |
| **Loss**           | MSELoss                                            |
| **LR Scheduler**   | ReduceLROnPlateau (`factor = 0.5`, `patience = 3`) |
| **Early Stopping** | `patience = 5`                                     |
| **Denoising**      | Add 5% Gaussian noise to input                     |
| **Epochs**         | 50                                                 |
| **Batch Size**     | 64                                                 |

---

## Evaluation

### Scoring Function

```python
def file_score(mel):
    mel = (mel - mean.squeeze()) / std.squeeze()
    segs = segment(mel, hop_length=256)
    segs = torch.tensor(segs[:, None, :, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        recon = model(segs)
        loss = ((recon - segs)**2).mean(dim=(1,2,3)).cpu().numpy()
    k = max(1, int(len(loss)*0.1))
    return np.mean(np.sort(loss)[-k:])
```

### Threshold & Metrics

```python
scores = normal_scores + abnormal_scores
labels = [0]*len(normal_scores) + [1]*len(abnormal_scores)
best_f1, best_thr = -1, None

for t in np.linspace(min(scores), max(scores), 200):
    preds = [int(s > t) for s in scores]
    f1 = f1_score(labels, preds)
    if f1 > best_f1:
        best_f1, best_thr = f1, t
```

---

## Results (Fan id_02)

| Metric        | Score |
| :------------ | :---- |
| **Precision** | 0.937 |
| **Recall**    | 0.741 |
| **F1-Score**  | 0.827 |
| **AUC-ROC**   | 0.905 |

---

## Visualization

```python
plt.figure(figsize=(8,5))
plt.hist(normal_scores, bins=30, alpha=0.6, label="Normal", color="#1f77b4", density=True)
plt.hist(abnormal_scores, bins=30, alpha=0.6, label="Anomalous", color="#ff7f0e", density=True)
plt.axvline(best_thr, color="red", linestyle="--", linewidth=1.5, label=f"Threshold={best_thr:.4f}")
plt.xlabel("Anomaly Score"); plt.ylabel("Density")
plt.title("Anomaly Score Distribution (Fan id_02)")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
```

---

## Setup & Usage

### Clone the Repository

```bash
git clone https://github.com/yourusername/fan-sound-anomaly-detector.git
cd fan-sound-anomaly-detector
pip install -r requirements.txt
```

### Download Dataset

Download the **MIMII Fan dataset** from [Zenodo](https://zenodo.org/record/3384388).
Extract it into:

```
data/fan/id_02/normal/
data/fan/id_02/abnormal/
```

### Run Training Notebook

Open the Jupyter notebook:

```
Sound_Anomaly_Detection.ipynb
```

and execute all cells sequentially.

### View Results

Final metrics and plots will appear in the notebook output.

---

## Requirements

```
numpy
scipy
librosa
soundfile
scikit-learn
matplotlib
torch
torchaudio
tqdm
```

*(See `requirements.txt` for exact versions.)*

---


## 👤 Author

**Vivek Sai Chinna Burada**
🔗 [GitHub @viveksaichinna](https://github.com/viveksaichinna) | [LinkedIn](https://www.linkedin.com/in/vivek-sai-chinna-burada-a50873215/)

---
