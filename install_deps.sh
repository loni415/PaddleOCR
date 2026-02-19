#!/bin/bash

# Script to install dependencies inside the PaddlePaddle Docker container

# Check if running inside Docker
if [ ! -f /.dockerenv ]; then
    echo "WARNING: This script appears to be running on the host machine, not inside the Docker container."
    echo "It is recommended to run this script inside the 'paddleocr' container to avoid polluting your system Python environment."
    echo "Press Ctrl+C to abort, or wait 5 seconds to continue..."
    sleep 5
fi

echo "Installing PaddleOCR dependencies..."

# Install requirements
pip install --upgrade pip
pip install -r requirements.txt

# Install PaddleOCR in editable mode
pip install -e .

echo "Installation complete!"
echo "You can now run PaddleOCR commands inside the container."
