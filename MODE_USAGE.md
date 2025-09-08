# MedusaFlow Modes: Design vs Docking

MedusaFlow now supports two distinct modes for molecular generation and optimization.

## Design Mode

**Purpose**: Generate new molecules from scratch based on predicted atom positions.

**Key Features**:
- Creates entirely new molecular structures
- Determines bonds between atoms based on predicted distances
- All bonds are treated as single bonds by default
- Uses distance-based bond formation rules from `const.MARGINS_EDM`
- **Default Model**: `./models/moad_design_bs32_date26-08_time09-19-04.380598/last.ckpt`

**Usage**:
```bash
python medusa_flow.py \
    pocket.pdb \
    output_design.sdf \
    --size 20 \
    --n_samples 5 \
    --mode design
```

**Required Arguments**:
- `pocket.pdb`: Path to protein pocket file (positional argument)
- `output_design.sdf`: Output file path ending with .sdf (positional argument)
- `--mode design`: Specifies design mode (optional, default)

**Optional Arguments**:
- `--size`: Number of atoms in generated molecules (default: 20)
- `--n_samples`: Number of molecules to generate (default: 5)
- `--model`: Custom model path (overrides default)

**Output**:
- Generated molecules in XYZ format
- Summary CSV with generation statistics
- Bond information determined by distance rules

## Docking Mode

**Purpose**: Update positions of existing ligand atoms while preserving bond structure.

**Key Features**:
- Takes an existing ligand as input
- Updates only atomic positions based on predictions
- Preserves all existing bond information
- No bond formation/determination needed
- **Default Model**: `./models/moad_docking_bs32_date26-08_time09-12-39.362212/last.ckpt`

**Usage**:
```bash
python medusa_flow.py \
    pocket.pdb \
    ligand.mol \
    output_docking.sdf \
    --n_samples 5 \
    --mode docking
```

**Required Arguments**:
- `pocket.pdb`: Path to protein pocket file (positional argument)
- `ligand.mol`: Path to input ligand file (positional argument)
- `output_docking.sdf`: Output file path ending with .sdf (positional argument)
- `--mode docking`: Specifies docking mode

**Optional Arguments**:
- `--n_samples`: Number of conformations to generate (default: 5)
- `--model`: Custom model path (overrides default)

**Output**:
- Updated ligand conformations in XYZ format
- Summary CSV with docking statistics
- Original bond structure preserved

## Mode Differences

| Aspect | Design Mode | Docking Mode |
|--------|-------------|--------------|
| **Input** | Pocket only | Pocket + Ligand |
| **Output** | New molecules | Updated ligand positions |
| **Bond Handling** | Distance-based determination | Preserved from input |
| **Validation** | Checks validity, connectivity, ring size | No validation needed |
| **Use Case** | Drug discovery, lead generation | Structure optimization, pose refinement |
| **Default Model** | `moad_design_bs32_date26-08_time09-19-04.380598/last.ckpt` | `moad_docking_bs32_date26-08_time09-12-39.362212/last.ckpt` |
| **Positional Args** | `pocket output` | `pocket ligand output` |

## Argument Structure

### Positional Arguments

**Design Mode**:
1. `pocket`: Path to protein pocket file (.pdb format)
2. `output`: Output file path (must end with .sdf)

**Docking Mode**:
1. `pocket`: Path to protein pocket file (.pdb format)
2. `ligand`: Path to ligand file (.mol, .pdb, .mol2, .sdf)
3. `output`: Output file path (must end with .sdf)

### Optional Arguments
- `--mode {design,docking}`: Operation mode (default: design)
- `--model MODEL`: Custom model path (overrides default)
- `--size SIZE`: Molecule size for design mode (default: 20)
- `--n_samples N_SAMPLES`: Number of samples (default: 5)
- `--random_seed SEED`: Random seed
- `--trajectory DIR`: Trajectory directory

## Technical Details

### Design Mode Bond Formation
Bonds are determined using distance-based rules in `src/molecule_builder.py`:
```python
def get_bond_order(atom1, atom2, distance, margins=const.MARGINS_EDM):
    # Returns bond order (0-3) based on atom types and distance
    # Default margins: [10, 5, 2] for single, double, triple bonds
```

### Docking Mode Position Update
Only atomic positions are updated in `build_molecules_docking()`:
```python
def build_molecules_docking(one_hot, x, node_mask, original_ligand):
    # Creates copy of original ligand
    # Updates only atom positions
    # Preserves all bond information
```

## Model Requirements

- **Design Mode**: Uses default model trained on design dataset
- **Docking Mode**: Uses default model trained on docking dataset
- **Custom Models**: Can be specified with `--model` parameter

## File Formats

Supported ligand formats:
- `.mol` - MDL Molfile
- `.pdb` - Protein Data Bank
- `.mol2` - Tripos Mol2
- `.sdf` - Structure Data File

## Examples

### Basic Usage
```bash
# Design mode with defaults
python medusa_flow.py pocket.pdb output.sdf

# Docking mode
python medusa_flow.py pocket.pdb ligand.mol output.sdf --mode docking
```

### Custom Parameters
```bash
# Design with custom size and samples
python medusa_flow.py pocket.pdb output.sdf --size 25 --n_samples 10

# Docking with custom model
python medusa_flow.py pocket.pdb ligand.mol output.sdf --mode docking --model custom_model.ckpt
```

### Argument Structure Summary
```bash
# Design mode
python medusa_flow.py <pocket> <output> [options]

# Docking mode  
python medusa_flow.py <pocket> <ligand> <output> [options]
```

See `test_modes.py` for complete usage examples and command templates.
