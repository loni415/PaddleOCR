#!/bin/bash

# PaddleOCR Setup for NVIDIA RTX 5090
# Using CUDA 12.6 / cuDNN 9.5 image for best compatibility with new hardware.

# Image: ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddle:3.0.0-gpu-cuda12.6-cudnn9.5-trt10.5
IMAGE_NAME="ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddle:3.0.0-gpu-cuda12.6-cudnn9.5-trt10.5"
CONTAINER_NAME="paddleocr"

echo "Starting Docker container for PaddleOCR..."

# Check if docker is installed
if ! command -v docker &> /dev/null
then
    echo "Docker could not be found. Please install Docker first."
    exit 1
fi

# Check if container exists
if [ "$(docker ps -aq -f name=^/${CONTAINER_NAME}$)" ]; then
    echo "Container '$CONTAINER_NAME' already exists."
    if [ "$(docker ps -aq -f status=exited -f name=^/${CONTAINER_NAME}$)" ]; then
        echo "Starting existing container..."
        docker start -ai "$CONTAINER_NAME"
    else
        echo "Container is already running. Entering..."
        docker exec -it "$CONTAINER_NAME" /bin/bash
    fi
    exit 0
fi

echo "Creating new container with image: $IMAGE_NAME"

# Run the container
# --gpus all: Enable GPU access
# --shm-size=32g: Increase shared memory size (recommended for large models)
# --network=host: Use host networking for simplicity
# -v $PWD:/paddle: Mount current directory to /paddle inside container
# -w /paddle: Set working directory to /paddle
# -it: Interactive terminal
docker run --gpus all \
    --name "$CONTAINER_NAME" \
    --shm-size=32g \
    --network=host \
    -v "$PWD":/paddle \
    -w /paddle \
    -it \
    "$IMAGE_NAME" \
    /bin/bash
