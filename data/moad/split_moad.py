import os
import sys
import random
import numpy as np

# Add the path to import db_utils from src
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from db_utils import create_connection

def add_split_column(conn):
    """Add split column to moad_pockets table if it doesn't exist"""
    cursor = conn.cursor()
    
    try:
        # Check if split column already exists
        cursor.execute("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'moad_pockets' AND column_name = 'split'
        """)
        
        if cursor.fetchone() is None:
            # Add split column
            cursor.execute("ALTER TABLE moad_pockets ADD COLUMN split VARCHAR(10)")
            print("Added 'split' column to moad_pockets table")
        else:
            print("'split' column already exists in moad_pockets table")
        
        conn.commit()
        cursor.close()
        return True
        
    except Exception as e:
        print(f"Error adding split column: {e}")
        conn.rollback()
        cursor.close()
        return False

def get_pocket_names(conn):
    """Get all pocket names from moad_pockets table"""
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT name FROM moad_pockets ORDER BY name")
        pocket_names = [row[0] for row in cursor.fetchall()]
        cursor.close()
        return pocket_names
        
    except Exception as e:
        print(f"Error getting pocket names: {e}")
        cursor.close()
        return []

def split_dataset(conn, pocket_names, train_ratio=0.8, val_size=50, test_size=1000, seed=42):
    """Split dataset into train/val/test sets"""
    
    # Set random seed for reproducibility
    random.seed(seed)
    np.random.seed(seed)
    
    # Shuffle the data
    shuffled_names = pocket_names.copy()
    random.shuffle(shuffled_names)
    
    total = len(shuffled_names)
    print(f"Total pockets: {total}")
    
    # Calculate split sizes
    test_size = min(test_size, int(total * (1 - train_ratio)))
    train_size = total - val_size - test_size
    
    # Ensure we have enough data
    if train_size <= 0:
        print("Error: Not enough data for splitting. Need more than val_size + test_size samples.")
        return False
    
    val_end = train_size + val_size
    
    # Split the data
    train_names = shuffled_names[:train_size]
    val_names = shuffled_names[train_size:val_end]
    test_names = shuffled_names[val_end:]
    
    print(f"Split sizes:")
    print(f"  Train: {len(train_names)}")
    print(f"  Validation: {len(val_names)}")
    print(f"  Test: {len(test_names)}")
    
    # Update database with split assignments
    cursor = conn.cursor()
    
    try:
        # Update train split
        cursor.executemany(
            "UPDATE moad_pockets SET split = 'train' WHERE name = %s",
            [(name,) for name in train_names]
        )
        
        # Update validation split
        cursor.executemany(
            "UPDATE moad_pockets SET split = 'val' WHERE name = %s",
            [(name,) for name in val_names]
        )
        
        # Update test split
        cursor.executemany(
            "UPDATE moad_pockets SET split = 'test' WHERE name = %s",
            [(name,) for name in test_names]
        )
        
        conn.commit()
        cursor.close()
        
        print("Successfully updated split assignments in database")
        return True
        
    except Exception as e:
        print(f"Error updating split assignments: {e}")
        conn.rollback()
        cursor.close()
        return False

def get_split_statistics(conn):
    """Get statistics about the dataset splits"""
    cursor = conn.cursor()
    
    try:
        # Get total counts by split
        cursor.execute("""
            SELECT split, COUNT(*) as count 
            FROM moad_pockets 
            WHERE split IS NOT NULL
            GROUP BY split 
            ORDER BY split
        """)
        
        split_counts = cursor.fetchall()
        
        print("\nDataset Split Statistics:")
        print("=" * 30)
        total_count = 0
        for split, count in split_counts:
            print(f"{split.upper():>10}: {count:>6} pockets")
            total_count += count
        
        print("-" * 30)
        print(f"{'TOTAL':>10}: {total_count:>6} pockets")
        
        # Get some example pocket names for each split
        print("\nExample pocket names by split:")
        for split in ['train', 'val', 'test']:
            cursor.execute("""
                SELECT name FROM moad_pockets 
                WHERE split = %s 
                ORDER BY name 
                LIMIT 5
            """, (split,))
            
            examples = [row[0] for row in cursor.fetchall()]
            if examples:
                print(f"{split.upper():>10}: {', '.join(examples)}")
        
        cursor.close()
        
    except Exception as e:
        print(f"Error getting split statistics: {e}")
        cursor.close()

def clear_split_assignments(conn):
    """Clear all split assignments (set to NULL)"""
    cursor = conn.cursor()
    
    try:
        cursor.execute("UPDATE moad_pockets SET split = NULL")
        conn.commit()
        cursor.close()
        print("Cleared all split assignments")
        return True
        
    except Exception as e:
        print(f"Error clearing split assignments: {e}")
        conn.rollback()
        cursor.close()
        return False

def main():
    """Main function to split MOAD dataset"""
    print("MOAD Dataset Splitting")
    print("=" * 50)
    
    # Configuration
    train_ratio = 0.8
    val_size = 50
    test_size = 1000
    seed = 42
    
    print(f"Configuration:")
    print(f"  Train ratio: {train_ratio}")
    print(f"  Validation size: {val_size}")
    print(f"  Test size: {test_size}")
    print(f"  Random seed: {seed}")
    
    # Connect to database
    conn = create_connection()
    
    try:
        # Step 1: Add split column if needed
        print("\nStep 1: Adding split column...")
        if not add_split_column(conn):
            print("Failed to add split column")
            return
        
        # Step 2: Get all pocket names
        print("\nStep 2: Getting pocket names...")
        pocket_names = get_pocket_names(conn)
        
        if not pocket_names:
            print("No pockets found in database")
            return
        
        # Step 3: Clear existing split assignments (optional)
        print("\nStep 3: Clearing existing split assignments...")
        clear_split_assignments(conn)
        
        # Step 4: Split the dataset
        print("\nStep 4: Splitting dataset...")
        if not split_dataset(conn, pocket_names, train_ratio, val_size, test_size, seed):
            print("Failed to split dataset")
            return
        
        # Step 5: Show statistics
        print("\nStep 5: Dataset statistics...")
        get_split_statistics(conn)
        
        print("\n" + "=" * 50)
        print("SPLITTING COMPLETE")
        print("=" * 50)
    
    finally:
        conn.close()

if __name__ == '__main__':
    main()
