# Deep Learning–Driven 3D Neural Structure Analysis with PointNet++ for Alzheimer’s Diagnosis

## Overview
An end-to-end medical imaging and deep learning pipeline that reconstructs 2D brain MRI slices into 3D point clouds and classifies Alzheimer’s disease across 4 stages using a **PointNet++** architecture.

## Problem Statement
Traditional 2D CNN models process MRI scans as flat 2D slices, losing critical volumetric depth and spatial relationships between brain regions. Meanwhile, full 3D voxel grids are computationally expensive. Converting MRI slices into **3D Point Clouds** preserves complete spatial geometry efficiently.

## Pipeline Architecture
1. **Image Preprocessing (`preprocess_and_pointcloud.py`):** Loads 2D MRI slices, applies grayscale normalization and Gaussian denoising using **OpenCV**, stacks slices along the Z-axis using **NumPy**, and filters background noise via thresholding to generate 3D point clouds `(x, y, z, intensity)` saved in `.ply` format via **Open3D**.
2. **3D Feature Learning (`pointnet2_model.py`):** Implements **PointNet++** in **PyTorch** using hierarchical Set Abstraction (Sampling, Grouping, and MLP layers) to extract both local structural shrinkage and global brain topology.
3. **Evaluation & Visualization (`evaluate.py`):** Evaluates multi-class classification performance across 4 stages (*Very Mild, Mild, Moderate, and Severe Demented*) and renders interactive 3D point cloud visualizations.

## Tech Stack
* **Language:** Python
* **Deep Learning:** PyTorch (PointNet++), TensorFlow/Keras (2D CNN Baseline)
* **3D & Image Processing:** OpenCV, Open3D, NumPy, Scikit-learn

## Results
* **3D PointNet++ Accuracy:** 93.10%
* **Precision:** 92.26% | **Sensitivity:** 92.26% | **ROC-AUC:** 96.33%

## Author
**Harini J**

