# 🌿 Plant Species Identification in Simulated Quadrat Images

A multi-label classification project using DINOv2 Vision Transformers (ViT) to identify plant species in synthetic quadrat scenes. Developed as part of the CS-GY 6923: Machine Learning course at NYU Tandon (Spring 2025).

---

## 🧠 Project Overview

This project tackles a real-world ecological challenge: **automating plant species identification** in quadrat images, which traditionally require expert botanists. We simulate multi-species quadrat scenes from single-species photos and train a Vision Transformer to classify species in each image.

### 🧪 Core Idea:
- Generate synthetic quadrat images using 50 species from the PlantCLEF 2025 dataset.
- Fine-tune a pretrained DINOv2 ViT for **multi-label classification**.
- Compare three model setups: base, head-trained, and full fine-tuned.

---

## 📂 Directory Structure

```bash
plantclef-quadrat-classification/
├── 1-filter-species-subset.ipynb
├── 2_download_Images_from_csv.ipynb
├── 3_dataset_analysis.ipynb
├── 4_Synthetic_Quadrat_Generation.ipynb
├── 5_label_mapping.ipynb.ipynb
├── 6_data-loader-and-training-and-logging.ipynb
├── 7_report.ipynb
├── 7_report_presentation.pdf
├── 1_6000_5e_trained/
│   ├── train.txt
│   ├── val.txt
│   └── metrics/
│       ├── full_epoch_metrics.csv
│       ├── warmup_metrics.csv
│       ├── *.png (loss + F1 curves)
├── data/ (excluded from repo)
│   └── README.md explains contents
└── README.md
```

---

## 📊 Dataset

| Type                    | Description                              |
|-------------------------|------------------------------------------|
| Individual Images       | ~30,000 high-res images (50 species)     |
| Synthetic Quadrats      | 6000 images (3–7 species per quadrat)    |
| Patch Format            | 1–4 patches/species on 2048×2048 canvas  |
| Metadata                | `.json` per image with species IDs, etc. |
| Optional                | Segmentation masks for future work       |


---

## 🧠 Model Training Pipeline

| Phase           | Strategy                    | Notes                                |
|----------------|-----------------------------|--------------------------------------|
| Base Model      | Pretrained DINOv2 ViT       | No training on our data              |
| Baseline        | Head-only fine-tuning       | 2 epochs, LR = 2e-3                  |
| Full Fine-tune  | Unfreeze + train all layers | +3 epochs, LR = 1e-5, LR scheduler   |

✅ Loss: `BCEWithLogitsLoss`  
✅ Metric: `Macro-F1 Score` (primary evaluation)

---

## 📈 Results Summary

| Model              | Metric       | Best Validation Score |
|--------------------|--------------|------------------------|
| Pretrained ViT     | Top-1 Acc.   | 42.42%                 |
| Head-only Training | Macro-F1     | 43%                    |
| Full Fine-tuning   | Macro-F1     | **63%**                |

📊 Plots available in `/1_6000_5e_trained/metrics/`

---

## 🗒️ How to Run

1. Download the dataset (or request access via OneDrive)
2. Start from notebook `1-filter-species-subset.ipynb`
3. Follow the numbered notebooks in order
4. Train the model using `6_data-loader-and-training-and-logging.ipynb`
5. View evaluation in `7_report.ipynb` and presentation in `7_report_presentation.pdf`

---

## 🧠 Model Checkpoints

You can download the trained model weights (head-only and fully fine-tuned) from our Kaggle Model Repository:

🔗 [Kaggle Model Repository](https://www.kaggle.com/models/namanvashishta/finetuned_6k_5e_quadrants)

Files available:
- `baseline_head.ckpt` – Head-only trained ViT
- `finetune_all.ckpt` – Fully fine-tuned ViT
