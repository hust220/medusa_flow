import torch
from .design3 import Design3Dataset
from .docking import DockingDataset
from .loaders import get_dataloader

def test_dataset(table_name='moad_dataset'):
    """Test function to verify dataset functionality"""
    try:
        print(f"Testing datasets with table: {table_name}...")
        
        # Test Design3Dataset
        print("\n--- Testing Design3Dataset ---")
        design_dataset = Design3Dataset(split='train', table_name=table_name)
        print(f"Design3Dataset size: {len(design_dataset)}")
        
        if len(design_dataset) > 0:
            sample = design_dataset[0]
            print("Sample keys:", list(sample.keys()))
            print("Sample shapes:")
            for key, value in sample.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape}")
                else:
                    print(f"  {key}: {type(value)} - {value}")
        
        # Test DockingDataset
        print("\n--- Testing DockingDataset ---")
        docking_dataset = DockingDataset(split='train', table_name=table_name)
        print(f"DockingDataset size: {len(docking_dataset)}")
        
        if len(docking_dataset) > 0:
            sample = docking_dataset[0]
            print("Sample keys:", list(sample.keys()))
            print("Sample shapes:")
            for key, value in sample.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape}")
                else:
                    print(f"  {key}: {type(value)} - {value}")
            
            # Test dataloader
            dataloader = get_dataloader(docking_dataset, batch_size=2, shuffle=False)
            batch = next(iter(dataloader))
            print("\nBatch keys:", list(batch.keys()))
            print("Batch shapes:")
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape}")
                else:
                    print(f"  {key}: {type(value)} - length {len(value)}")

        print("\nDataset test completed successfully!")
        
    except Exception as e:
        print(f"Error in dataset test: {str(e)}")
        raise e

if __name__ == "__main__":
    test_dataset()
