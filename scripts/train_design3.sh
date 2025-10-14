#!/bin/bash

module load cuda/12.8

echo "Starting MedusaFlow Design Training..."

python train_medusa_flow.py  --config configs/train_moad_design3.yml
echo "Design training completed!"
