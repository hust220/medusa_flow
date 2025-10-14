#!/bin/bash

module load cuda/12.8

# Train MedusaFlow Docking Model
echo "Starting MedusaFlow Docking Training..."

python train_medusa_flow.py  --config configs/train_moad_docking.yml --resume moad_docking_bs64_date09-09_time13-34-32.862806

echo "Docking training completed!"
