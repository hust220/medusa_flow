import argparse
import torch

from src.apps import Design3Mode, DockingMode, Design2Mode

parser = argparse.ArgumentParser()
parser.add_argument(
    'pocket', action='store', type=str,
    help='Path to the file with pocket atoms (.pdb)'
)
parser.add_argument(
    'ligand', action='store', type=str, nargs='?', default=None,
    help='Path to ligand file (required for docking mode, optional for design3/design2)'
)
parser.add_argument(
    'output', action='store', type=str,
    help='Output directory (must end with .sdf)'
)
parser.add_argument(
    '--model', action='store', type=str, required=False,
    help='Path to the MedusaFlow model (optional, will use default based on mode)'
)
parser.add_argument(
    '--size', action='store', type=str, required=False, default='20',
    help='Compound size (int) or allowed size boundaries (comma-separated integers) or path to the size prediction model'
)
parser.add_argument(
    '--n_samples', action='store', type=int, required=False, default=5,
    help='Number of compounds to generate'
)
parser.add_argument(
    '--random_seed', action='store', type=int, required=False, default=None,
    help='Random seed'
)
parser.add_argument(
    '--trajectory', action='store', type=str, required=False, default=None,
    help='trajectory directory'
)
parser.add_argument(
    '--mode', action='store', type=str, required=False, default='docking',
    choices=['design3', 'docking', 'design2'],
    help='Mode: design3 (generate new molecules) or docking (update existing ligand positions) or design2 (generate new molecules)'
)
parser.add_argument(
    '--steps', action='store', type=int, required=False, default=None,
    help='Override sampling steps (frames); if None, use model default'
)

def get_mode_class(mode):
    """Get the appropriate mode class based on mode string"""
    mode_classes = {
        'design3': Design3Mode,
        'docking': DockingMode,
        'design2': Design2Mode
    }
    return mode_classes.get(mode)

if __name__ == '__main__':
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # Validate output file extension
    if not args.output.endswith('.sdf'):
        raise ValueError('Output file must end with .sdf')

    # Mode-specific validation
    if args.mode == 'docking' and args.ligand is None:
        raise ValueError("Ligand file is required for docking mode")
    elif args.mode in ['design3', 'design2'] and args.ligand is not None:
        print(f"Warning: Ligand file '{args.ligand}' provided but not needed for {args.mode} mode")

    # Get mode class and create instance
    ModeClass = get_mode_class(args.mode)
    if ModeClass is None:
        raise ValueError(f'Unknown mode: {args.mode}')
    
    # Model selection is now handled automatically by each mode class using pick_latest
    if args.model is not None:
        print(f'Using specified model: {args.model}')
    
    # Create mode instance with args
    mode_instance = ModeClass(device, args)
    
    # Run the mode
    mode_instance.run()