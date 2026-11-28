# Use the official PyTorch image with CUDA support as the base
FROM pytorch/pytorch:2.2.0-cuda11.8-cudnn8-runtime

# Set environment variables to prevent interactive prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies (git for cloning, build-essential for extension wheels if needed)
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Upgrade pip
RUN pip install --upgrade pip

# Install Python scientific and microscopy dependencies
RUN pip install \
    numpy \
    pandas \
    pyarrow \
    scipy \
    cupy-cuda11x \
    matplotlib \
    tifffile \
    nd2 \
    zarr \
    tqdm \
    rich \
    psutil \
    tomli \
    ssqueezepy \
    pystackreg

# Clone and install the cellstream repository
ARG CELLSTREAM_BRANCH=cellstream2
RUN git clone --branch ${CELLSTREAM_BRANCH} https://github.com/CoyleLab-UW-Madison/cellstream.git && \
    cd cellstream && \
    pip install -e .

# Example usage:
#   docker run --gpus all -v /local/data:/app/data cellstream-headless cellstream run /app/data/pipeline.toml
#   docker run --gpus all -v /local/data:/app/data cellstream-headless python /app/cellstream/examples/cwt/cellstream_cwt_example___generate_cwts.py
CMD ["/bin/bash"]
