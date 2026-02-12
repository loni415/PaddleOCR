---
comments: true
---

# Advanced Server Installation Guide

This guide provides detailed step-by-step installation instructions for PaddleOCR on high-performance server configurations, particularly those with modern NVIDIA GPUs (RTX 40/50 series), newer operating systems, and potential compatibility challenges.

## Target Server Configuration

This guide is optimized for servers with specifications similar to:

| Component | Specification | Notes |
|-----------|---------------|-------|
| **GPU** | NVIDIA GeForce RTX 5090 / 4090 | 32 GB+ VRAM, Compute Capability 8.9+ |
| **System RAM** | 64 GB+ | Recommended for large-scale OCR processing |
| **Storage** | 300 GB+ Available | For models, datasets, and Docker images |
| **OS** | Debian/Ubuntu (including unstable releases) | Also applicable to RHEL, CentOS, Rocky Linux |
| **GPU Driver** | NVIDIA 550+ | Open or proprietary kernel modules |
| **Container Runtime** | Docker 20.10+ | Required for recommended installation |

## Installation Challenges & Solutions

### Common Issues with Modern Servers

1. **Python 3.13+ System Default**: Many bleeding-edge distributions (Debian sid, Arch, Fedora Rawhide) ship with Python 3.13, which is not yet supported by most ML frameworks including PaddlePaddle.

2. **Missing CUDA Toolkit on PATH**: Server environments often have GPU drivers installed but lack the full CUDA toolkit needed for compiling custom operators.

3. **Compute Capability Mismatches**: Newer GPUs (RTX 5090 with compute capability 12.0) may not be fully supported by older ML framework versions.

4. **Rolling Release Instability**: Unstable/rolling distributions can have package conflicts and ABI incompatibilities.

**Recommended Solution**: Use Docker containers with pre-configured environments to avoid these issues entirely.

---

## Installation Method 1: Docker (Recommended)

This method provides the most reliable and reproducible environment, especially for servers with system Python 3.13+ or missing CUDA toolkits.

### Step 1: Verify Docker and GPU Access

```bash
# Connect to your server
ssh user@your-server-ip

# Verify Docker is installed and accessible
docker --version
# Expected output: Docker version 20.10.0 or higher

# Verify GPU access
nvidia-smi
# Verify driver version is 550+ for RTX 5090/4090

# Test Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.0.1-base-ubuntu22.04 nvidia-smi
```

### Step 2: Create a Working Directory

```bash
# Create and navigate to a persistent workspace
mkdir -p ~/paddleocr-workspace
cd ~/paddleocr-workspace

# Create a directory for model caching (optional but recommended)
mkdir -p ~/paddleocr-models
```

### Step 3: Choose and Pull the Official PaddleOCR Docker Image

**For GPU Servers (Recommended for RTX 5090/4090):**

```bash
# CUDA 12.6 + cuDNN 9.5 + TensorRT 10.5 (Latest, recommended for RTX 50 series)
docker pull ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlex/paddlex:paddlex3.0.1-paddlepaddle3.0.0-gpu-cuda12.6-cudnn9.5-trt10.5

# CUDA 11.8 + cuDNN 8.9 + TensorRT 8.6 (Better compatibility, recommended for RTX 40 series)
docker pull ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlex/paddlex:paddlex3.0.1-paddlepaddle3.0.0-gpu-cuda11.8-cudnn8.9-trt8.6
```

**For CPU-Only Servers:**

```bash
docker pull ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlex/paddlex:paddlex3.0.1-paddlepaddle3.0.0-cpu
```

### Step 4: Run the PaddleOCR Container

**For GPU Servers:**

```bash
# Using CUDA 12.6 image (for RTX 5090)
docker run -it --gpus all \
    --name paddleocr-rtx5090 \
    --shm-size=8g \
    --network=host \
    -v ~/paddleocr-workspace:/workspace \
    -v ~/paddleocr-models:/root/.paddleocr \
    ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlex/paddlex:paddlex3.0.1-paddlepaddle3.0.0-gpu-cuda12.6-cudnn9.5-trt10.5 \
    /bin/bash

# OR using CUDA 11.8 image (for RTX 4090 or better compatibility)
docker run -it --gpus all \
    --name paddleocr-rtx4090 \
    --shm-size=8g \
    --network=host \
    -v ~/paddleocr-workspace:/workspace \
    -v ~/paddleocr-models:/root/.paddleocr \
    ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlex/paddlex:paddlex3.0.1-paddlepaddle3.0.0-gpu-cuda11.8-cudnn8.9-trt8.6 \
    /bin/bash
```

**Parameters Explained:**
- `--gpus all`: Grants access to all GPUs
- `--shm-size=8g`: Increases shared memory for data loading (critical for performance)
- `--network=host`: Uses host networking for easier access to services
- `-v ~/paddleocr-workspace:/workspace`: Mounts your workspace for persistent storage
- `-v ~/paddleocr-models:/root/.paddleocr`: Caches downloaded models to avoid re-downloading

**For CPU-Only Servers:**

```bash
docker run -it \
    --name paddleocr-cpu \
    --shm-size=8g \
    --network=host \
    -v ~/paddleocr-workspace:/workspace \
    -v ~/paddleocr-models:/root/.paddleocr \
    ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlex/paddlex:paddlex3.0.1-paddlepaddle3.0.0-cpu \
    /bin/bash
```

### Step 5: Install PaddleOCR Inside the Container

You are now inside the Docker container. The PaddleX base image already includes PaddlePaddle.

```bash
# Verify PaddlePaddle installation
python -c "import paddle; print('Paddle version:', paddle.__version__); print('GPU available:', paddle.device.cuda.device_count())"

# Install PaddleOCR with full features
python -m pip install "paddleocr[all]"

# Or install only basic OCR functionality
# python -m pip install paddleocr
```

### Step 6: Verify Installation

```bash
# Test basic import
python -c "
from paddleocr import PaddleOCR
import paddle

print('=' * 60)
print('PaddleOCR Installation Verification')
print('=' * 60)
print(f'Paddle version: {paddle.__version__}')
print(f'GPU count: {paddle.device.cuda.device_count()}')

if paddle.device.cuda.device_count() > 0:
    print(f'GPU name: {paddle.device.cuda.get_device_name(0)}')
    props = paddle.device.cuda.get_device_properties(0)
    print(f'Compute capability: {props.major}.{props.minor}')
    print(f'Total memory: {props.total_memory / (1024**3):.2f} GB')

print('\\nInitializing PaddleOCR...')
ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=True, show_log=False)
print('✓ PaddleOCR initialized successfully!')
"
```

### Step 7: Run a Test OCR Task

```bash
# Download a test image
wget -O test_image.jpg https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/doc/imgs_en/img_12.jpg

# Run OCR using CLI
paddleocr ocr -i test_image.jpg

# Or using Python
python -c "
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=True)
result = ocr.ocr('test_image.jpg', cls=True)

print('\\nOCR Results:')
print('-' * 60)
for idx, line in enumerate(result[0]):
    bbox, (text, confidence) = line
    print(f'{idx+1}. {text} (confidence: {confidence:.2f})')
"
```

### Step 8: Configure for Long-Running Processes

For production deployments, use `tmux` or `screen` to keep containers running in the background:

```bash
# Exit the container (Ctrl+D or type 'exit')

# Start tmux session on host
tmux new -s paddleocr

# Re-attach to the container
docker start -ai paddleocr-rtx5090

# Your container is now running in tmux
# Detach from tmux: Ctrl+B, then D
# Re-attach later: tmux attach -t paddleocr
```

### Step 9: Optimize for High-Performance GPUs

Create a configuration file inside the container:

```bash
cat > /workspace/paddleocr_config.py << 'EOF'
"""
PaddleOCR configuration optimized for RTX 5090/4090 servers.
Source this file or import before running OCR tasks.
"""
import os

# Memory allocation strategy - allow dynamic growth
os.environ['FLAGS_allocator_strategy'] = 'auto_growth'

# Use 90% of GPU memory (adjust if running multiple processes)
os.environ['FLAGS_fraction_of_gpu_memory_to_use'] = '0.9'

# Enable cuDNN exhaustive search for optimal convolution algorithms
os.environ['FLAGS_cudnn_exhaustive_search'] = '1'

# Increase convolution workspace size for modern GPUs
os.environ['FLAGS_conv_workspace_size_limit'] = '4096'

# Enable TensorCore FP16 optimizations for Ampere/Ada/Blackwell GPUs
os.environ['FLAGS_cudnn_batchnorm_spatial_persistent'] = '1'

# Disable NCCL P2P (may help with single-GPU setups)
os.environ['FLAGS_enable_nccl_dynamic_check'] = '0'

print("✓ PaddleOCR optimized for high-performance GPU")
EOF
```

Use the configuration:

```python
# In your Python scripts
import sys
sys.path.insert(0, '/workspace')
import paddleocr_config

from paddleocr import PaddleOCR
ocr = PaddleOCR(use_gpu=True)
```

---

## Installation Method 2: Conda/Mamba

If you prefer not to use Docker or need to work directly on the host system, use Conda to manage Python environments.

### Step 1: Install Miniforge (Recommended over Anaconda)

Miniforge provides a faster solver (Mamba) and defaults to conda-forge packages.

```bash
# Download Miniforge installer
cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh

# Install Miniforge
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3

# Initialize shell
~/miniforge3/bin/conda init bash
source ~/.bashrc

# Verify installation
conda --version
mamba --version
```

### Step 2: Create a Python 3.10 Environment

PaddlePaddle requires Python 3.8-3.12. Python 3.10 offers the best compatibility.

```bash
# Create environment
mamba create -n paddleocr python=3.10 -y

# Activate environment
conda activate paddleocr

# Verify Python version
python --version
# Expected: Python 3.10.x
```

### Step 3: Install CUDA Toolkit (Optional but Recommended)

Installing CUDA in the Conda environment ensures all dependencies are consistent:

```bash
# For CUDA 12.0 (compatible with RTX 5090/4090)
mamba install -c nvidia cuda-toolkit=12.0 -y

# Verify
nvcc --version
```

### Step 4: Install PaddlePaddle

**For GPU Servers:**

```bash
# CUDA 12.6
python -m pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# OR CUDA 11.8
python -m pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
```

**For CPU-Only Servers:**

```bash
python -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
```

### Step 5: Install PaddleOCR

```bash
# Full installation
python -m pip install "paddleocr[all]"

# Or basic installation
# python -m pip install paddleocr
```

### Step 6: Verify Installation

Use the same verification script from Step 6 of the Docker method.

### Step 7: Configure Environment Variables

Add to `~/.bashrc` or `~/.conda/envs/paddleocr/etc/conda/activate.d/env_vars.sh`:

```bash
# Create activation script
mkdir -p ~/miniforge3/envs/paddleocr/etc/conda/activate.d
cat > ~/miniforge3/envs/paddleocr/etc/conda/activate.d/env_vars.sh << 'EOF'
#!/bin/bash
export FLAGS_allocator_strategy=auto_growth
export FLAGS_fraction_of_gpu_memory_to_use=0.9
export FLAGS_cudnn_exhaustive_search=1
export FLAGS_conv_workspace_size_limit=4096
EOF

chmod +x ~/miniforge3/envs/paddleocr/etc/conda/activate.d/env_vars.sh

# Reactivate environment to apply
conda deactivate
conda activate paddleocr
```

---

## Installation Method 3: System Python with pyenv

**⚠️ Warning**: Only use this method if you cannot use Docker or Conda, and your system Python is incompatible (e.g., Python 3.13+).

### Step 1: Install pyenv

```bash
# Install dependencies
sudo apt-get update
sudo apt-get install -y build-essential libssl-dev zlib1g-dev \
    libbz2-dev libreadline-dev libsqlite3-dev wget curl llvm \
    libncurses5-dev libncursesw5-dev xz-utils tk-dev \
    libffi-dev liblzma-dev python3-openssl git

# Install pyenv
curl https://pyenv.run | bash

# Add to ~/.bashrc
cat >> ~/.bashrc << 'EOF'
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init --path)"
eval "$(pyenv init -)"
EOF

source ~/.bashrc
```

### Step 2: Install Python 3.10 with pyenv

```bash
# Install Python 3.10
pyenv install 3.10.13

# Set as global default
pyenv global 3.10.13

# Verify
python --version
# Expected: Python 3.10.13
```

### Step 3: Follow Conda Method Steps 4-7

After setting up Python 3.10 with pyenv, follow Steps 4-7 from the Conda installation method.

---

## Performance Optimization for RTX 5090/4090

### Enable High-Performance Inference

After installation, enable PaddleOCR's high-performance inference mode:

```bash
# Install high-performance inference dependencies
paddleocr install_hpi_deps gpu
```

**Usage:**

```python
from paddleocr import PaddleOCR

# Enable high-performance inference
ocr = PaddleOCR(
    use_angle_cls=True,
    lang='en',
    use_gpu=True,
    enable_hpi=True  # Enable high-performance inference
)

result = ocr.ocr('image.jpg')
```

Or via CLI:

```bash
paddleocr ocr -i image.jpg --enable_hpi True
```

For more details, see [High-Performance Inference](./high_performance_inference.en.md).

### Batch Processing Configuration

For high-throughput scenarios with RTX 5090's 32GB VRAM:

```python
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_gpu=True,
    enable_hpi=True,
    det_db_box_thresh=0.5,
    max_batch_size=16,  # Increase for high VRAM GPUs
    rec_batch_num=16    # Batch size for recognition
)
```

### Memory Management

For servers with multiple GPUs or shared environments:

```python
import paddle

# Set visible GPUs
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use only GPU 0

# Limit memory usage to allow other processes
paddle.set_device('gpu:0')
```

---

## Troubleshooting

### Issue 1: "CUDA driver version is insufficient"

**Symptoms**: Error mentioning CUDA driver version mismatch.

**Solution**:
```bash
# Check driver version
nvidia-smi

# For RTX 5090, ensure driver >= 550.54.14
# For RTX 4090, ensure driver >= 520.61.05

# Update driver if needed (example for Debian/Ubuntu)
sudo apt-get update
sudo apt-get install -y nvidia-driver-560
sudo reboot
```

### Issue 2: Out of Memory (OOM) Errors

**Symptoms**: `RuntimeError: Out of memory`

**Solution**:
```python
# Reduce batch sizes
ocr = PaddleOCR(
    max_batch_size=4,
    rec_batch_num=4
)

# Or enable memory optimization
import os
os.environ['FLAGS_fraction_of_gpu_memory_to_use'] = '0.7'
```

### Issue 3: Slow Model Download

**Symptoms**: Model downloads timing out or very slow.

**Solution**:
```bash
# Pre-download models manually
mkdir -p ~/.paddleocr/whl
cd ~/.paddleocr/whl

# Download detection model (example for English PP-OCRv4)
wget https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_det_infer.tar
tar -xf en_PP-OCRv4_det_infer.tar

# Download recognition model
wget https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_infer.tar
tar -xf en_PP-OCRv4_rec_infer.tar

# Download angle classification model
wget https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar
tar -xf ch_ppocr_mobile_v2.0_cls_infer.tar
```

### Issue 4: Import Errors with System Python 3.13

**Symptoms**: `ImportError` or `ModuleNotFoundError` when importing PaddlePaddle or PaddleOCR.

**Solution**: PaddlePaddle does not support Python 3.13 yet. **Use Docker or Conda with Python 3.10** (recommended methods).

### Issue 5: Docker Container Won't Start with GPU Access

**Symptoms**: Error starting Docker container with `--gpus all`.

**Solution**:
```bash
# Install nvidia-container-toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Restart Docker daemon
sudo systemctl restart docker

# Test again
docker run --rm --gpus all nvidia/cuda:12.0.1-base-ubuntu22.04 nvidia-smi
```

### Issue 6: TensorRT Not Found (High-Performance Inference)

**Symptoms**: Warning about TensorRT not being available.

**Solution**: See Section 1.2 of [High-Performance Inference](./high_performance_inference.en.md) for TensorRT installation instructions.

---

## Production Deployment Checklist

Before deploying to production, verify:

- [ ] GPU driver version meets requirements (550+ for RTX 5090)
- [ ] Docker container restarts automatically (`docker run --restart=unless-stopped`)
- [ ] Model files are cached locally (mounted volume for `~/.paddleocr`)
- [ ] Logs are being captured and rotated
- [ ] Resource limits are configured (`--memory=32g --cpus=8`)
- [ ] Monitoring is set up (GPU utilization, memory, temperature)
- [ ] Batch sizes are tuned for your workload
- [ ] High-performance inference is enabled and tested
- [ ] Error handling and retry logic is implemented

---

## Additional Resources

- [PaddleOCR Main Installation Guide](../installation.en.md)
- [High-Performance Inference Guide](./high_performance_inference.en.md)
- [Docker Deployment Best Practices](https://docs.docker.com/develop/dev-best-practices/)
- [NVIDIA Container Toolkit Documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- [PaddlePaddle Installation Guide](https://www.paddlepaddle.org.cn/install/quick)

---

## Summary: Which Method to Choose?

| Scenario | Recommended Method | Reason |
|----------|-------------------|--------|
| System Python 3.13+ | **Docker** | Avoids Python version incompatibility |
| Missing CUDA toolkit | **Docker** | Includes all required CUDA components |
| Production deployment | **Docker** | Reproducible, isolated, easy to manage |
| Development/experimentation | **Conda** | Flexible, easy to modify packages |
| Cannot use Docker | **Conda** | Best alternative to Docker |
| Multiple Python versions needed | **pyenv + Conda** | Maximum flexibility |
| Simple CPU-only setup | **pip in venv** | Simplest, works for basic cases |

**For the server configuration described at the beginning of this guide (RTX 5090, Debian sid, Python 3.13), we strongly recommend using Docker (Method 1).**
