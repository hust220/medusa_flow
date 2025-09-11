# Configuration Files

This directory contains configuration files for training MedusaFlow models on different tasks.

## Available Configurations

### 1. `train_moad.yml` (Default)
- **Task**: Docking (default configuration)
- **Dataset**: MOAD dataset
- **Purpose**: General training configuration

### 2. `train_moad_docking.yml`
- **Task**: Docking
- **Dataset**: MOAD dataset
- **Purpose**: Specific configuration for protein-ligand docking

### 3. `train_moad_design3.yml`
- **Task**: Design3 (3D)
- **Dataset**: MOAD dataset
- **Purpose**: Specific configuration for 3D protein-ligand design

### 4. `train_moad_design2.yml`
- **Task**: Design2 (2D)
- **Dataset**: MOAD dataset
- **Purpose**: Specific configuration for 2D protein-ligand design

## Configuration Structure

All configuration files are organized into the following sections:

### Basic Settings
- `exp_name`: Experiment name for logging
- `checkpoints`: Directory for saving model checkpoints
- `logs`: Directory for saving logs
- `device`: Training device (gpu/cpu)
- `log_iterations`: Logging frequency
- `wandb_entity`: Weights & Biases entity name
- `no_wandb`: Disable WandB logging (True/False)
- `enable_progress_bar`: Enable/disable progress bar
- `resume`: Path to checkpoint for resuming training

### Dataset Settings
- `dataset`: Task type (`docking`, `design3`, or `design2`)
- `table_name`: Database table name for loading data

### Model Settings
- `model`: Model architecture (`egnn_dynamics`)

### Training Parameters
- `lr`: Learning rate
- `batch_size`: Batch size
- `n_epochs`: Number of training epochs
- `test_epochs`: Frequency of testing
- `n_stability_samples`: Number of samples for stability computation

### Flow Matching Parameters
- `flow_matching_steps`: Number of sampling steps
- `flow_matching_sigma`: Noise level for flow matching

### EGNN Parameters
- `n_layers`: Number of EGNN layers
- `nf`: Number of features
- `attention`: Use attention mechanism
- `tanh`: Use tanh activation in coordinate MLP
- `norm_constant`: Normalization constant
- `inv_sublayers`: Number of invariant sublayers
- `sin_embedding`: Use sinusoidal embedding
- `normalization_factor`: Normalization factor for aggregation
- `aggregation_method`: Aggregation method (`sum` or `mean`)
- `normalization`: Normalization type (`batch_norm`)

### Data Processing Parameters
- `data_augmentation`: Enable data augmentation
- `center_of_mass`: Center of mass strategy (`fragments` or `anchors`)
- `graph_type`: Graph construction type (`FC`, `4A`, `FC-4A`, `FC-10A-4A`)
- `normalize_factors`: Normalization factors for [x, categorical, integer]

## Usage

### Training Docking Model
```bash
python train_medusa_flow.py --config configs/train_moad_docking.yml
```

### Training Design3 Model
```bash
python train_medusa_flow.py --config configs/train_moad_design3.yml
```

### Training Design2 Model
```bash
python train_medusa_flow.py --config configs/train_moad_design2.yml
```

### Using Default Configuration
```bash
python train_medusa_flow.py --config configs/train_moad.yml
```

### Overriding Parameters
You can override any parameter from the command line:
```bash
python train_medusa_flow.py --config configs/train_moad_docking.yml --lr 1e-4 --batch_size 32
python train_medusa_flow.py --config configs/train_moad_design3.yml --lr 1e-4 --batch_size 32
python train_medusa_flow.py --config configs/train_moad_design2.yml --lr 1e-4 --batch_size 32
```

### WandB Configuration
The project uses WandB for experiment tracking. To set up WandB:

1. Create a `wandb_api_key.txt` file in the project root with your API key:
```
your_api_key_here
```

2. The API key will be automatically used when running training scripts.

### Disabling WandB Logging
If you want to disable WandB logging:
```bash
python train_medusa_flow.py --config configs/train_moad_docking.yml --no_wandb
```

## Key Differences Between Tasks

### Docking Task (`dataset: docking`)
- Merges protein and ligand into a single graph
- Uses concatenated protein/ligand one-hots for `node_attr`
- Includes backbone edges for proteins
- Cross-edges between protein and ligand without distance information

### Design3 Task (`dataset: design3`)
- 3D design task with distance features
- Uses concatenated protein/ligand one-hots for `one_hot`
- Sets `node_attr` to all ones
- Ligand internal edges are fully connected with distance and bond features

### Design2 Task (`dataset: design2`)
- 2D design task without distance features
- Uses concatenated protein/ligand one-hots for `one_hot`
- Sets `node_attr` to all ones
- Ligand internal edges are fully connected with bond features only

## Database Integration

All configurations now use database loading instead of `.pt` files:
- Data is loaded from the specified `table_name` in the database
- Caching mechanism is implemented for efficient data loading
- No need for `data`, `train_data_prefix`, or `val_data_prefix` parameters

## Recent Changes

- Removed unused parameters: `activation`, `condition_time`, `include_charges`, etc.
- Reorganized parameters into logical groups
- Added database integration parameters
- Simplified configuration structure
- Added support for both docking and design tasks
