# Development Environment Setup: Single-View 3D Reconstruction

This document records the step-by-step setup of the development environment for verifying single-view 3D reconstruction algorithms and camera geometry models without external computer vision frameworks or deep learning dependencies.

---

## 1. Environment Architecture

- **Operating System:** Windows 11 (PowerShell) / WSL2 compatible
- **Editor:** Visual Studio Code (VS Code)
- **Runtime:** Python 3.11+
- **Virtual Environment:** Python native `venv` (`.venv`)
- **Package Manager:** `uv` (Rust-based, ultra-fast Python package installer)

---

## 2. Core Dependencies & Purposes

All modules are lightweight and focused entirely on linear algebra, numerical array processing, and interactive visualization:

| Package | Purpose |
| :--- | :--- |
| `uv` | High-performance dependency resolution and package installation |
| `numpy` | Homogeneous coordinates, matrix transformations, SVD decomposition |
| `scipy` | Nonlinear least-squares optimization (Bundle Adjustment / Levenberg-Marquardt) |
| `pillow` | Raw image decoding into `(H, W, 3)` numerical arrays |
| `matplotlib` | 2D image plane inspection and 3D wireframe/point cloud plotting |
| `ipympl` | Interactive Matplotlib backend for Jupyter (`%matplotlib widget`) |
| `ipykernel` | Jupyter kernel integration within VS Code |

---

## 3. Step-by-Step Installation Guide

### Step 1: Create and Activate Virtual Environment

Open PowerShell in the project root directory (`singleview`) and execute:

```powershell
# Create an isolated virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\activate

# Development Environment Setup: Single-View 3D Reconstruction

This document records the step-by-step setup of the development environment for verifying single-view 3D reconstruction algorithms and camera geometry models without external computer vision frameworks or deep learning dependencies.

---

## 1. Environment Architecture

- **Operating System:** Windows 11 (PowerShell) / WSL2 compatible
- **Editor:** Visual Studio Code (VS Code)
- **Runtime:** Python 3.11+
- **Virtual Environment:** Python native `venv` (`.venv`)
- **Package Manager:** `uv` (Rust-based, ultra-fast Python package installer)

---

## 2. Core Dependencies & Purposes

All modules are lightweight and focused entirely on linear algebra, numerical array processing, and interactive visualization:

| Package | Purpose |
| :--- | :--- |
| `uv` | High-performance dependency resolution and package installation |
| `numpy` | Homogeneous coordinates, matrix transformations, SVD decomposition |
| `scipy` | Nonlinear least-squares optimization (Bundle Adjustment / Levenberg-Marquardt) |
| `pillow` | Raw image decoding into `(H, W, 3)` numerical arrays |
| `matplotlib` | 2D image plane inspection and 3D wireframe/point cloud plotting |
| `ipympl` | Interactive Matplotlib backend for Jupyter (`%matplotlib widget`) |
| `ipykernel` | Jupyter kernel integration within VS Code |

---

## 3. Step-by-Step Installation Guide

### Step 1: Create and Activate Virtual Environment

Open PowerShell in the project root directory (`singleview`) and execute:

```powershell
# Create an isolated virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\activate
