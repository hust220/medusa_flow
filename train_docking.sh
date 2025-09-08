#!/bin/bash

module load cuda/12.8

# Train MedusaFlow Docking Model
echo "Starting MedusaFlow Docking Training..."

RESUME=moad_docking_bs64_date04-09_time11-32-46.213997
python train_medusa_flow.py  --config configs/train_moad_docking.yml --resume $RESUME
# python train_medusa_flow.py  --config configs/train_moad_docking.yml

echo "Docking training completed!"
