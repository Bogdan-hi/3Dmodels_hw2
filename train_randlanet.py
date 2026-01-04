import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import open3d as o3d
import open3d.ml.torch as ml3d

# Dataset

ds = ml3d.datasets.SemanticKITTI(
    dataset_path="poss",
    name="poss",
    cache_dir="./cache_poss",
    use_cache=False,
    training_split=["00", "01", "02", "03"],
    validation_split=["05"],
    test_split=["04"],
)

# Model

model = ml3d.models.RandLANet(
    num_classes=ds.num_classes,
    in_channels=4
)

# Pipeline

pipeline = ml3d.pipelines.SemanticSegmentation(
    model=model,
    dataset=ds,
    max_epoch=50,
    batch_size=8,
    val_batch_size=8,
    logs_dir="./poss_logs",
    test_result_folder="./poss_test",
    optimizer={"lr": 0.01},
    device="cuda"
)

# Load pretrained weights

pipeline.load_ckpt(
    ckpt_path="checkpoints/randlanet_semantickitti_202201071330utc.pth",
    is_resume=False
)

# Train

pipeline.run_train()

# Test

pipeline.run_test()