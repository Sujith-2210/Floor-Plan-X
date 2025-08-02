#!/usr/bin/env python3
"""
Test script to verify local crop directories are accessible and contain files
"""

import os
import sys

def test_crop_directories():
    """Test the local crop directories"""
    
    crop_paths = {
        'floor': 'data/processed/rectified_crops/floor',
        'wall': 'data/processed/rectified_crops/wall', 
        'ceiling': 'data/processed/rectified_crops/ceiling'
    }
    
    print("Testing local crop directories...")
    print("=" * 50)
    
    total_files = 0
    all_directories_exist = True
    
    for surface, path in crop_paths.items():
        print(f"\n{surface.upper()} Directory: {path}")
        
        if os.path.exists(path):
            try:
                files = [f for f in os.listdir(path) if f.endswith('.png')]
                file_count = len(files)
                total_files += file_count
                
                print(f"  ✓ Directory exists")
                print(f"  ✓ Contains {file_count} PNG files")
                
                if files:
                    print(f"  Sample files:")
                    for i, filename in enumerate(files[:5]):
                        print(f"    - {filename}")
                    if len(files) > 5:
                        print(f"    ... and {len(files) - 5} more files")
                else:
                    print(f"  ⚠ No PNG files found")
                    
            except Exception as e:
                print(f"  ✗ Error reading directory: {e}")
                all_directories_exist = False
        else:
            print(f"  ✗ Directory does not exist")
            all_directories_exist = False
    
    print("\n" + "=" * 50)
    print(f"SUMMARY:")
    print(f"  Total PNG files found: {total_files}")
    print(f"  All directories accessible: {'Yes' if all_directories_exist else 'No'}")
    
    if total_files > 0 and all_directories_exist:
        print(f"  Status: ✓ Ready for processing")
        return True
    else:
        print(f"  Status: ✗ Issues found - check directory structure")
        return False

def check_data_structure():
    """Check the overall data structure"""
    print("\nChecking overall data structure...")
    print("-" * 30)
    
    expected_paths = [
        'data',
        'data/processed',
        'data/processed/rectified_crops',
        'data/input',
        'plan2scene',
        'conf/plan2scene'
    ]
    
    for path in expected_paths:
        if os.path.exists(path):
            print(f"  ✓ {path}")
        else:
            print(f"  ✗ {path} (missing)")

if __name__ == "__main__":
    print("Plan2Scene Local Crop Directory Test")
    print("====================================")
    
    # Check overall structure
    check_data_structure()
    
    # Test crop directories
    success = test_crop_directories()
    
    if success:
        print("\n🎉 All checks passed! The app should work with local directories.")
        sys.exit(0)
    else:
        print("\n❌ Some issues found. Please check the directory structure.")
        sys.exit(1)