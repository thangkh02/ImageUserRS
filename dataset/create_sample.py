#!/usr/bin/env python
"""
Generate sample dataset for PixelRec testing.

Creates a small CSV with implicit feedback interactions for quick testing.
Format: [item_id, user_id, timestamp] (no header)
"""

import pandas as pd
import numpy as np
import os

def create_sample_dataset(n_users=100, n_items=200, n_interactions=10000, output_file='dataset/sample_mini.csv'):
    """
    Create sample interaction CSV for PixelRec.
    
    Args:
        n_users: Number of unique users
        n_items: Number of unique items
        n_interactions: Total interactions
        output_file: Output CSV path
    """
    print(f"🔄 Generating sample dataset...")
    print(f"   Users: {n_users}, Items: {n_items}, Interactions: {n_interactions}")
    
    np.random.seed(42)
    
    interactions = []
    for i in range(n_interactions):
        interactions.append({
            'item_id': f'i{np.random.randint(0, n_items):05d}',
            'user_id': f'u{np.random.randint(0, n_users):05d}',
            'timestamp': 1609459200 + (i % 86400 * 10)  # Spread over ~10 days
        })
    
    # Create DataFrame
    df = pd.DataFrame(interactions)
    
    # Remove duplicates (keep first = implicit feedback)
    df = df.drop_duplicates(subset=['user_id', 'item_id'], keep='first')
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"   After duplicate removal: {len(df)} unique interactions")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Save to CSV (no header, format: item_id,user_id,timestamp)
    df.to_csv(output_file, sep=',', header=False, index=False)
    
    print(f"\n✅ Sample dataset created: {output_file}")
    print(f"   Unique users: {df['user_id'].nunique()}")
    print(f"   Unique items: {df['item_id'].nunique()}")
    print(f"   Total interactions: {len(df)}")
    print(f"   Avg interactions per user: {len(df) / df['user_id'].nunique():.2f}")
    print(f"\n📋 Sample rows:")
    print(df.head(5).to_string(index=False))
    
    return df

if __name__ == '__main__':
    # Create small sample for testing
    df = create_sample_dataset(
        n_users=100,
        n_items=200,
        n_interactions=10000,
        output_file='dataset/sample_mini.csv'
    )
    
    # Also print sample format verification
    print(f"\n🔍 Format verification:")
    with open('dataset/sample_mini.csv', 'r') as f:
        lines = f.readlines()[:5]
        for line in lines:
            print(f"   {line.strip()}")
    
    print(f"\n✨ Ready to use with config:")
    print(f"   dataset: sample_mini")
    print(f"   data_path: dataset")
