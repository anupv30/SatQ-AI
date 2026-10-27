import os
import random
from typing import Tuple, Optional, List
import numpy as np

try:
    import torch  # type: ignore
    from torch.utils.data import Dataset  # type: ignore
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    Dataset = object


class SatelliteDataset(Dataset):
    """PyTorch Dataset for Satellite Multi-Spectral Imagery and Segmentation Masks.

    Supports both real GeoTIFF/PNG satellite scenes and simulated Earth observation scenes
    with 4 Land Cover Classes (0: Background/Soil, 1: Water, 2: Vegetation, 3: Urban).
    """

    def __init__(
        self,
        image_paths: Optional[List[str]] = None,
        mask_paths: Optional[List[str]] = None,
        num_samples: int = 100,
        img_size: Tuple[int, int] = (256, 256),
        in_channels: int = 3,
        num_classes: int = 4,
        is_train: bool = True
    ):
        self.image_paths = image_paths or []
        self.mask_paths = mask_paths or []
        self.num_samples = len(self.image_paths) if self.image_paths else num_samples
        self.img_size = img_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.is_train = is_train

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not HAS_TORCH:
            raise ImportError("PyTorch is required to use SatelliteDataset.")

        # Generate or load satellite image and ground-truth segmentation mask
        if self.image_paths and idx < len(self.image_paths):
            image, mask = self._load_sample(self.image_paths[idx], self.mask_paths[idx] if self.mask_paths else None)
        else:
            image, mask = self._generate_synthetic_sample()

        # Data augmentation for training
        if self.is_train:
            image, mask = self._apply_augmentations(image, mask)

        # Convert to PyTorch tensors (Image: [C, H, W] float32 in [0, 1], Mask: [H, W] int64)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask).long()

        return image_tensor, mask_tensor

    def _generate_synthetic_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generates realistic synthetic multi-spectral satellite scenes and ground-truth mask."""
        h, w = self.img_size
        image = np.zeros((h, w, self.in_channels), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.int64)

        # Base soil / background (Class 0: Goldenrod / Brown)
        image[:] = [180, 140, 90]
        mask[:] = 0

        # Add Water Body (Class 1: Blue)
        water_h_start = random.randint(int(h * 0.4), int(h * 0.6))
        water_w_end = random.randint(int(w * 0.3), int(w * 0.6))
        image[water_h_start:, :water_w_end] = [30, 144, 255]
        mask[water_h_start:, :water_w_end] = 1

        # Add Forest / Vegetation (Class 2: Dark Green)
        veg_h_end = random.randint(int(h * 0.3), int(h * 0.5))
        veg_w_start = random.randint(int(w * 0.4), int(w * 0.7))
        image[:veg_h_end, veg_w_start:] = [34, 139, 34]
        mask[:veg_h_end, veg_w_start:] = 2

        # Add Urban / Built-up Sector (Class 3: Slate Gray)
        urban_h_start = random.randint(0, int(h * 0.3))
        urban_w_end = random.randint(int(w * 0.2), int(w * 0.4))
        image[urban_h_start:urban_h_start + int(h*0.3), :urban_w_end] = [128, 128, 140]
        mask[urban_h_start:urban_h_start + int(h*0.3), :urban_w_end] = 3

        # Add Gaussian noise for remote sensing realism
        noise = np.random.normal(0, 5, image.shape).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return image, mask

    def _apply_augmentations(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Applies spatial rotations and flips."""
        if random.random() > 0.5:
            image = np.fliplr(image)
            mask = np.fliplr(mask)
        if random.random() > 0.5:
            image = np.flipud(image)
            mask = np.flipud(mask)
        return image.copy(), mask.copy()

    def _load_sample(self, img_path: str, mask_path: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Loads sample from filesystem."""
        from PIL import Image
        pil_img = Image.open(img_path).convert("RGB").resize(self.img_size)
        image = np.array(pil_img)
        
        if mask_path and os.path.exists(mask_path):
            pil_mask = Image.open(mask_path).convert("L").resize(self.img_size)
            mask = np.array(pil_mask, dtype=np.int64)
        else:
            mask = np.zeros(self.img_size, dtype=np.int64)
        
        return image, mask
