# Underwater Image Enhancement using Learning Attention Network (LAnet)

This project presents a deep learning-based Learning Attention Network (LAnet) designed to enhance underwater images by correcting color distortion, improving contrast, and restoring visual clarity.

---

## 📌 Problem Overview

Underwater environments cause images to suffer from:

- Strong blue/green color dominance  
- Low contrast and haziness  
- Loss of important visual details  

These degradations reduce image usability in marine research and computer vision applications.

---

## 🧠 Model Approach

The proposed LAnet model uses:

- Convolutional neural networks for feature extraction  
- Attention mechanisms to focus on important regions  
- Perceptual loss to preserve high-level image features  

This allows the network to generate visually enhanced underwater images.

---

## 📊 Dataset

The dataset used in this project is sourced from Kaggle.

👉 Download link: https://www.kaggle.com/datasets/saisathwikaitha/uieb-py3-8-rft-dataset

After downloading, place the dataset inside:


---

## 🚀 Training the Model

Run the training script:

```bash
python train.py

python test.py

📈 Results

Enhanced sample images and comparisons are provided in the results/ folder, demonstrating improved color correction and visibility.

📦 Installation

Install required packages:

pip install -r requirements.txt

🛠 Technologies Used

Python

PyTorch / TensorFlow

OpenCV

Deep Learning

Attention Networks

