import os
import shutil
from pathlib import Path

# Optional but highly recommended: PIL for image validation
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("WARNING: Pillow (PIL) is not installed. Image corruption checking will be skipped.")
    print("To enable full validation, run: pip install Pillow")

def is_valid_image(path):
    """Check if an image is valid and readable."""
    if not HAS_PIL:
        return True # Without PIL, assume file is valid just by existing
        
    try:
        # verify() is fast but doesn't trap all errors
        with Image.open(path) as img:
            img.verify()
            
        # load() reads the actual pixel data and catches decoding errors
        with Image.open(path) as img:
            img.load()
        return True
    except Exception:
        # Any exception (IOError, SyntaxError, etc.) means it's corrupted or unreadable
        return False

def create_subset():
    base_dir = Path(".")
    
    # Input paths
    au_dir = base_dir / "archive" / "CASIA2" / "Au"
    tp_dir = base_dir / "archive" / "CASIA2" / "Tp"
    gt_dir = base_dir / "archive" / "CASIA2" / "CASIA 2 Groundtruth"

    # Output paths
    out_real = base_dir / "data" / "raw" / "images" / "real"
    out_fake = base_dir / "data" / "raw" / "images" / "fake"
    out_masks = base_dir / "data" / "raw" / "masks"

    # Configuration
    target_count = 300

    # 1. Basic sanity checks for input directories
    for d in [au_dir, tp_dir, gt_dir]:
        if not d.exists():
            print(f"ERROR: Could not find required input directory: {d}")
            print("Make sure you are running this script from the project root.")
            return

    # 2. Create output structure
    print("Creating and clearing output directories...")
    for d in [out_real, out_fake, out_masks]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    
    # 3. Process Authentic (Real) Images
    print(f"\nScanning for up to {target_count} authentic (Au) images...")
    real_count = 0
    for img_path in au_dir.iterdir():
        if img_path.is_file() and img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']:
            if is_valid_image(img_path):
                shutil.copy2(img_path, out_real / img_path.name)
                real_count += 1
                if real_count % 25 == 0:
                    print(f"  Copied {real_count} real images...")
                if real_count >= target_count:
                    break
            else:
                print(f"  Skipping corrupted image: {img_path.name}")
    print(f"Done! Extracted {real_count} real images.")

    # 4. Process Tampered (Fake) Images with Masks
    print(f"\nScanning for up to {target_count} tampered (Tp) images & masks...")
    fake_count = 0
    for img_path in tp_dir.iterdir():
        if img_path.is_file() and img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp']:
            
            # Predict ground truth mask name
            mask_name = f"{img_path.stem}_gt.png"
            mask_path = gt_dir / mask_name
            
            # Some CASIA iterations use .tif for masks, trying .tif if .png fails
            if not mask_path.exists():
                mask_name_tif = f"{img_path.stem}_gt.tif"
                if (gt_dir / mask_name_tif).exists():
                    mask_path = gt_dir / mask_name_tif
            
            # Check availability and validity
            if mask_path.exists() and is_valid_image(mask_path):
                if is_valid_image(img_path):
                    shutil.copy2(img_path, out_fake / img_path.name)
                    shutil.copy2(mask_path, out_masks / mask_path.name)
                    fake_count += 1
                    
                    if fake_count % 25 == 0:
                        print(f"  Copied {fake_count} fake images & masks...")
                    if fake_count >= target_count:
                        break
                else:
                    print(f"  Skipping corrupted fake image: {img_path.name}")
            else:
                # We skip missing or corrupted masks silently to avoid console spam
                pass
                
    print(f"Done! Extracted {fake_count} fake images and corresponding masks.")
    
    print("\n==================================")
    print("SUBSET CREATION COMPLETE!")
    print(f"Real Images: {out_real}")
    print(f"Fake Images: {out_fake}")
    print(f"Masks:       {out_masks}")
    print("==================================")

if __name__ == '__main__':
    create_subset()
