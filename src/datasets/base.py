import time
import pickle
import numpy as np
from torch.utils.data import Dataset
from ..db_utils import db_connection

class BaseDataset(Dataset):
    def __init__(self, device=None, split='train', table_name='moad_dataset'):
        self.device = device
        self.split = split
        self.table_name = table_name
        self.cache = {}  # Instance-level cache

        try:
            with db_connection() as conn:
                start_time = time.time()
                print(f'Loading dataset IDs from {table_name} table...')
                cursor = conn.cursor()                    
                cursor.execute(f"""
                    SELECT id, name
                    FROM {table_name}
                    WHERE split = %s 
                      AND pocket_size > %s AND ligand_size > %s
                      AND pocket_nedges > %s AND ligand_nedges > %s
                    ORDER BY id
                """, (split, 3, 7, 2, 2))
                results = cursor.fetchall()
                self.ids = [row[0] for row in results]
                self.names = [row[1] for row in results]
                cursor.close()
                print(f'Loaded dataset IDs from {table_name}, Time: ', time.time() - start_time, 's')
            
            self.valid_indices = np.arange(len(self.ids))
            print(f"Found {len(self.valid_indices)} valid entries for split '{split}'")
        except Exception as e:
            print(f"Error loading dataset from database: {str(e)}")
            raise e

    def __len__(self):
        return len(self.valid_indices)

    def _load_graph_data(self, item_id):
        """Load pocket and ligand graph data from database"""
        if item_id not in self.cache:
            with db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"""
                    SELECT name,
                        pocket_one_hot, pocket_edge_index, pocket_edge_attr, pocket_coords,
                        ligand_one_hot, ligand_edge_index, ligand_edge_attr, ligand_coords
                    FROM {self.table_name}
                    WHERE id = %s
                """, (item_id,))
                sample = cursor.fetchone()
                cursor.close()
                            
            self.cache[item_id] = {
                'name': sample[0],
                'pocket_one_hot': pickle.loads(sample[1]),
                'pocket_edge_index': pickle.loads(sample[2]),
                'pocket_edge_attr': pickle.loads(sample[3]),
                'pocket_coords': pickle.loads(sample[4]),
                'ligand_one_hot': pickle.loads(sample[5]),
                'ligand_edge_index': pickle.loads(sample[6]),
                'ligand_edge_attr': pickle.loads(sample[7]),
                'ligand_coords': pickle.loads(sample[8])
            }
        
        return self.cache[item_id]
