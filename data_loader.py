import os
import cv2
import numpy as np
import torch
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from albumentations.pytorch import ToTensorV2
import random


IMAGE_EXTS = ('.png', '.jpg', '.jpeg')


def split_defect_files(img_files, train_ratio=1/3, seed=0):
    """
    [논문 반영] Sec. 4 Dataset: 결함 image-mask 쌍의 1/3로 학습하고,
    나머지 2/3의 마스크는 정상 이미지에 적용해 생성(평가)에 사용.

    Args:
        img_files: 결함 이미지 파일명 리스트
        train_ratio: 학습에 사용할 비율 (None 또는 >= 1.0 이면 전부 학습용)
        seed: 분할 고정용 seed (학습/생성에서 같은 값을 써야 split이 일치)
    Returns:
        (train_files, heldout_files) - 각각 정렬된 리스트
    """
    files = sorted(img_files)
    if train_ratio is None or train_ratio >= 1.0 or len(files) == 0:
        return files, []
    shuffled = files[:]
    random.Random(seed).shuffle(shuffled)
    n_train = max(1, int(round(len(files) * train_ratio)))
    return sorted(shuffled[:n_train]), sorted(shuffled[n_train:])


def find_mask_path(mask_dir, img_file):
    """결함 이미지 파일명에 대응하는 마스크 경로 반환 (`<base>_mask.png` 우선, 없으면 base 포함 파일)"""
    base_name = os.path.splitext(img_file)[0]
    mask_path = os.path.join(mask_dir, f"{base_name}_mask.png")
    if os.path.exists(mask_path):
        return mask_path
    possible_masks = sorted([f for f in os.listdir(mask_dir) if base_name in f])
    return os.path.join(mask_dir, possible_masks[0]) if possible_masks else None


class MVTecDefectDataset(Dataset):
    def __init__(self, root_dir, object_class, split="train", transform=None, defect_type=None, dilate_mask=False, mask_kernel_size=3,
                 train_ratio=None, split_seed=0, resize_to_target=True, target_size=512, layout="default"):
        """
        layout (데이터 폴더 구조):
            "default":     <obj>/train/defective/<type>, <obj>/train/defective_masks/<type>, <obj>/test/good
            "flux_mvtec7": <obj>/train/<type> (이미 1/3로 split된 학습 결함 이미지, 'good' 제외),
                           <obj>/ground_truth/<type>/<name>_mask.png (전체 마스크), <obj>/train/good
                           → split이 이미 되어 있으므로 train_ratio는 None(또는 1.0)으로 사용
        [논문 반영 추가 인자]
            train_ratio: 결함 쌍 중 학습에 쓸 비율 (논문: 1/3). None이면 초안처럼 전부 사용
            split_seed: split 고정 seed
            resize_to_target: True면 모든 이미지를 target_size로 resize한 뒤 augmentation
                              (초안은 작은 이미지만 upscale, 큰 이미지는 512 patch를 crop → 전체 객체 맥락 손실)
        """
        """
        Args:
            root_dir (str): Directory with MVTec AD dataset
            object_class (str): Object class (e.g., 'bottle', 'cable', etc.)
            split (str): 'train' or 'test'
            transform: Optional transform to be applied
            defect_type (str): Specific defect type to load (e.g., 'broken_large'). 
                              If None, loads all defect types.
        """
        # Ensure path uses correct operating system format
        self.root_dir = os.path.normpath(root_dir)
        self.object_class = object_class
        self.split = split
        self.transform = transform
        self.target_defect_type = defect_type
        self.dilate_mask = dilate_mask
        self.mask_kernel_size = mask_kernel_size
        self.train_ratio = train_ratio
        self.split_seed = split_seed
        self.resize_to_target = resize_to_target
        self.target_size = target_size
        self.layout = layout

        # 레이아웃별 디렉터리 (상대 경로 조각)
        if layout == "flux_mvtec7":
            self.defect_subdir = ("train",)
            self.mask_subdir = ("ground_truth",)
            self.good_subdir = ("train", "good")
            self.excluded_types = {"good"}
        elif layout == "default":
            self.defect_subdir = ("train", "defective")
            self.mask_subdir = ("train", "defective_masks")
            self.good_subdir = ("test", "good")
            self.excluded_types = set()
        else:
            raise ValueError(f"Unknown layout: {layout}")
        
        print(f"Initializing Dataset: root_dir={self.root_dir}, object_class={object_class}, split={split}")
        if defect_type:
            print(f"Target defect type: {defect_type}")
        
        # Identify defect types
        self.defect_types = []
        if split == "train":
            # [초안] defect_path = os.path.join(self.root_dir, object_class, "train", "defective")
            defect_path = os.path.join(self.root_dir, object_class, *self.defect_subdir)
            print(f"Searching for defect types in: {defect_path}")
            if os.path.exists(defect_path):
                all_defect_types = sorted([d for d in os.listdir(defect_path)
                                           if os.path.isdir(os.path.join(defect_path, d)) and d not in self.excluded_types])
                
                # If a specific type is requested, only use that
                if defect_type and defect_type in all_defect_types:
                    self.defect_types = [defect_type]
                    print(f"Using specified defect type: {self.defect_types}")
                elif defect_type:
                    print(f"Warning: Requested defect type '{defect_type}' not found. Available: {all_defect_types}")
                    self.defect_types = all_defect_types
                else:
                    self.defect_types = all_defect_types
                print(f"Found defect types: {self.defect_types}")
            else:
                print(f"Warning: Directory does not exist {defect_path}")
                
                # Debugging helper: Check parent directory
                parent_dir = os.path.dirname(defect_path)
                if os.path.exists(parent_dir):
                    print(f"Parent directory {parent_dir} exists, containing: {os.listdir(parent_dir)}")
                
                if os.path.exists(self.root_dir):
                    root_contents = os.listdir(self.root_dir)
                    print(f"Root {self.root_dir} exists, containing: {root_contents[:5]}... ({len(root_contents)} items total)")

        # Load image and mask paths
        self.images = []
        self.masks = []
        
        # Handle Test Split (only loads the 'good' directory for anomaly detection baselines)
        if split == "test":
            # [초안] good_dir = os.path.join(self.root_dir, object_class, "test", "good")
            good_dir = os.path.join(self.root_dir, object_class, *self.good_subdir)
            print(f"Loading test set from: {good_dir}")
            if os.path.exists(good_dir):
                good_files = sorted([f for f in os.listdir(good_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
                print(f"Found {len(good_files)} 'good' samples in test set")
                
                for good_file in good_files:
                    self.images.append(os.path.join(good_dir, good_file))
                    # Masks are generated randomly for good images during training/inference
                    self.masks.append(None)
            else:
                print(f"Warning: Test directory not found {good_dir}")
                
        # Load Defect Images (Train Split)
        else:
            for defect_type in self.defect_types:
                # [초안] img_dir = os.path.join(self.root_dir, object_class, "train", "defective", defect_type)
                # [초안] mask_dir = os.path.join(self.root_dir, object_class, "train", "defective_masks", defect_type)
                img_dir = os.path.join(self.root_dir, object_class, *self.defect_subdir, defect_type)
                mask_dir = os.path.join(self.root_dir, object_class, *self.mask_subdir, defect_type)
                
                print(f"Processing defect: {defect_type}")
                print(f"  Images: {img_dir}")
                print(f"  Masks:  {mask_dir}")
                
                if os.path.exists(img_dir) and os.path.exists(mask_dir):
                    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
                    print(f"  Found {len(img_files)} image files")

                    # [논문 반영] 1/3 학습 split
                    if self.train_ratio is not None and self.train_ratio < 1.0:
                        img_files, heldout_files = split_defect_files(img_files, self.train_ratio, self.split_seed)
                        print(f"  Split (train_ratio={self.train_ratio:.3f}, seed={self.split_seed}): "
                              f"{len(img_files)} train / {len(heldout_files)} held-out (생성용 마스크)")
                    
                    matched = 0
                    for img_file in img_files:
                        img_path = os.path.join(img_dir, img_file)
                        
                        # Convention: mask is base_name + _mask.png
                        base_name = os.path.splitext(img_file)[0]
                        mask_file = f"{base_name}_mask.png"
                        mask_path = os.path.join(mask_dir, mask_file)
                        
                        # Fallback for alternative mask naming patterns
                        if not os.path.exists(mask_path):
                            possible_masks = [f for f in os.listdir(mask_dir) if base_name in f]
                            if possible_masks:
                                mask_path = os.path.join(mask_dir, possible_masks[0])
                            else:
                                print(f"  Warning: No mask found for {img_file}, skipping")
                                continue
                        
                        self.images.append(img_path)
                        self.masks.append(mask_path)
                        matched += 1
                    
                    print(f"  Successfully paired {matched} image-mask sets")
        
        print(f"Total loaded: {len(self.images)} {split} images")
        if len(self.images) == 0:
            print("Warning: Dataset is empty!")

    def __len__(self):
        return len(self.images)
    
    def generate_random_mask(self, image_size):
        """Generate random rectangular masks for object loss (integrity learning)"""
        mask = np.zeros(image_size, dtype=np.float32)
        num_rectangles = 30
        
        h, w = image_size
        for _ in range(num_rectangles):
            # Rectangle size between 3% and 25% of image dimensions
            min_size = int(min(h, w) * 0.03)
            max_size = int(min(h, w) * 0.25)
            
            rect_h = np.random.randint(min_size, max_size)
            rect_w = np.random.randint(min_size, max_size)
            
            y = np.random.randint(0, h - rect_h)
            x = np.random.randint(0, w - rect_w)
            
            mask[y:y+rect_h, x:x+rect_w] = 1.0
            
        return mask
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        
        # Load image (OpenCV loads BGR, convert to RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load ground truth mask or generate a random one
        if mask_path is not None:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Dilate mask (only if enabled)
            if self.dilate_mask:
                # Ensure kernel size is odd, otherwise OpenCV crashes
                k_size = self.mask_kernel_size if self.mask_kernel_size % 2 == 1 else self.mask_kernel_size + 1
                
                kernel = np.ones((k_size, k_size), np.uint8)
                mask = cv2.dilate(mask, kernel, iterations=1)

            mask = mask.astype(np.float32) / 255.0  # Normalize to [0, 1]
        else:
            mask = self.generate_random_mask((image.shape[0], image.shape[1]))
        
        # --- NEW CODE START: SMART RESIZING ---
        h, w = image.shape[:2]
        target_size = self.target_size

        # [논문 반영] 모든 이미지를 target_size로 resize (이후 x[1.0, 1.125] scale + 원래 크기로 crop)
        if self.resize_to_target:
            if (h, w) != (target_size, target_size):
                interp = cv2.INTER_AREA if (h > target_size or w > target_size) else cv2.INTER_CUBIC
                image = cv2.resize(image, (target_size, target_size), interpolation=interp)
                mask = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

        # [초안] smart resizing (resize_to_target=False일 때만 사용)
        # Case 1: Image is too small (e.g., 400x400) -> Upscale it
        elif h < target_size or w < target_size:
            # Use INTER_CUBIC to keep lines as sharp as possible
            image = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
            if mask is not None:
                # Use NEAREST for masks to avoid creating gray pixels at edges
                mask = cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
        
        # Case 2: Image is large (1024x1024) -> Do nothing here! 
        # The RandomCrop in the transform will handle it, preserving full detail.
        # --- NEW CODE END ---

        # Apply Albumentations transformations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Create background (masked image) for the inpainting input: I * (1 - M)
        background = image * (1 - mask)
        
        # Adjusted mask used for Object Loss calculation
        adjusted_mask = mask + 0.3 * (1 - mask) if mask_path is None else mask
        
        return {
            'image': image,
            'mask': mask,
            'background': background,
            'adjusted_mask': adjusted_mask,
            'is_defect': mask_path is not None,
            'object_class': self.object_class
        }

def get_data_loaders(root_dir, object_class, batch_size=4, defect_type=None, dilate_mask=False, mask_kernel_size=3,
                     train_ratio=1/3, split_seed=0, resize_to_target=True, layout="default", num_workers=4):
    """Creates training and testing DataLoaders with preprocessing pipelines

    [논문 반영] train_ratio=1/3 (Sec. 4), resize_to_target=True
    layout="flux_mvtec7"이면 학습 이미지가 이미 1/3로 split되어 있으므로 train_ratio를 무시합니다.
    """
    if layout == "flux_mvtec7" and train_ratio is not None and train_ratio < 1.0:
        print(f"[layout=flux_mvtec7] train split이 이미 되어 있어 train_ratio={train_ratio:.3f}를 무시합니다.")
        train_ratio = None
    
    # Training pipeline: Includes random scaling for better generalization
    train_transform = A.Compose([
        A.RandomScale(scale_limit=(0.0, 0.125), p=1.0),  # Random scale between 1.0 and 1.125
        A.RandomCrop(height=512, width=512),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2()
    ], additional_targets={'mask': 'mask', 'background': 'image', 'adjusted_mask': 'mask'})
    
    # Test pipeline: Simple resize and normalize
    test_transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2()
    ], additional_targets={'mask': 'mask', 'background': 'image', 'adjusted_mask': 'mask'})
    
    train_dataset = MVTecDefectDataset(
        root_dir=root_dir,
        object_class=object_class,
        split="train",
        transform=train_transform,
        defect_type=defect_type,
        dilate_mask=dilate_mask,
        mask_kernel_size=mask_kernel_size,
        train_ratio=train_ratio,
        split_seed=split_seed,
        resize_to_target=resize_to_target,
        layout=layout
    )

    test_dataset = MVTecDefectDataset(
        root_dir=root_dir,
        object_class=object_class,
        split="test",
        transform=test_transform,
        dilate_mask=dilate_mask,
        mask_kernel_size=mask_kernel_size,
        layout=layout
    )
    
    # 결함 이미지 수가 batch_size보다 적으면(예: wood/color 2장) 복원 추출로 batch를 채움
    train_sampler = None
    if 0 < len(train_dataset) < batch_size:
        from torch.utils.data import RandomSampler
        train_sampler = RandomSampler(train_dataset, replacement=True, num_samples=batch_size)
        print(f"[DataLoader] 학습 이미지 {len(train_dataset)}장 < batch {batch_size} → 복원 추출로 batch 채움")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader
