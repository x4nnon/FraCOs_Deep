# need to transfer across the MetaGridEnv folder
# and then pip install . inside the folder 

# use the container name of tc2034/fracos_a
FROM python:3.9-slim

# Install dependencies
RUN apt-get update
RUN apt-get install -y build-essential
RUN apt-get install -y python3-dev
RUN apt-get install -y libgl1-mesa-dev libglu1-mesa-dev
RUN apt-get install -y libglib2.0-0

RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118


RUN pip install --upgrade pip

RUN pip install \
    gym \
    pygame \
    matplotlib \
    pybullet \
    joblib \
    umap-learn \
    pandas \
    gymnasium \
    swig \
    tyro \
    cffi \
    imageio \
    tensorflow \
    imblearn \
    ModernGL \
    wandb \
    "stable-baselines3[extra]" \
    minigrid \
    transformers \
    timm \
    procgen \
    pympler \
    einops \
    hdbscan \
    IPython
    
# hare run -it --gpus device=7  -v "$(pwd)":/app tc2034/fracos_a bash
# a949a2366eeaf95169770ca10c361c6dea1e03d7