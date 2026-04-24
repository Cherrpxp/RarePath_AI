"""
Test script for data fetching
Run this to validate the Orphanet API integration
"""

import sys
import json
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from fetch_data import OrphanetDataFetcher

def test_fetch_thalassemia():
    """Test fetching Thalassemia data"""
    print("\n" + "="*70)
    print("RarePath AI - Thalassemia Data Fetching Test")
    print("="*70)
    
    fetcher = OrphanetDataFetcher(output_dir="../data")
    
    # Fetch Thalassemia data (ORPHA:848)
    print("\n[1] Fetching Thalassemia data from Orphanet API...")
    thalassemia_data = fetcher.fetch_thalassemia_data(orpha_id="848")
    
    if thalassemia_data.get('data', {}).get('orphanet'):
        print("✓ Successfully retrieved Thalassemia data")
        
        disease_info = thalassemia_data['data']['orphanet']
        
        print(f"\n[2] Disease Information:")
        print(f"    Disease Name: {disease_info.get('name')}")
        print(f"    ORPHA ID: {disease_info.get('orpha_id')}")
        print(f"    Classification: {disease_info.get('classified')}")
        
        genes = disease_info.get('genes', [])
        print(f"\n[3] Associated Genes: {len(genes)} found")
        for i, gene in enumerate(genes[:10], 1):
            print(f"    {i}. {gene.get('symbol')} - {gene.get('name')}")
        
        if len(genes) > 10:
            print(f"    ... and {len(genes) - 10} more genes")
        
        # Save data
        print(f"\n[4] Saving data...")
        filepath = fetcher.save_data(thalassemia_data, "test_thalassemia_data.json")
        print(f"✓ Data saved to: {filepath}")
        
        # Load and verify
        print(f"\n[5] Verifying saved data...")
        loaded_data = fetcher.load_data("test_thalassemia_data.json")
        if loaded_data:
            print("✓ Data successfully loaded from file")
        else:
            print("✗ Failed to load data")
        
        print("\n" + "="*70)
        print("Test completed successfully!")
        print("="*70 + "\n")
        
        return True
    else:
        print("✗ Failed to fetch Thalassemia data")
        print("\nPossible reasons:")
        print("1. No internet connection")
        print("2. Orphanet API is temporarily unavailable")
        print("3. ORPHA:848 not found in database")
        return False

if __name__ == "__main__":
    success = test_fetch_thalassemia()
    sys.exit(0 if success else 1)
