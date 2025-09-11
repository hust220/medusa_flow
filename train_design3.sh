#!/bin/bash

module load cuda/12.8

# Train MedusaFlow Design Model
echo "Starting MedusaFlow Design Training..."

# RESUME=moad_design_bs32_date26-08_time09-19-04.380598
# python train_medusa_flow.py  --config configs/train_moad_design.yml --resume $RESUME
python train_medusa_flow.py  --config configs/train_moad_design3.yml

echo "Design training completed!"
