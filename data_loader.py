import os

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset, RandomSampler

IMAGE_EXTS = ('.png', '.jpg', '.jpeg')
TARGET_SIZE = 512

# MVTec AD 원본 폴더 구조
#   <root>/<obj>/train/good/NNN.png                    정상 이미지 (생성 입력)
#   <root>/<obj>/test/<type>/NNN.png                   결함 이미지 ('good' 제외)
#   <root>/<obj>/ground_truth/<type>/NNN_mask.png      결함 마스크


def list_images(directory):
    """폴더 안 이미지 파일명을 정렬해서 반환 (Thumbs.db, readme.txt 같은 비이미지·숨김 파일 제외)"""
    if not os.path.isdir(directory):
        return []
    return sorted(name for name in os.listdir(directory)
                  if name.lower().endswith(IMAGE_EXTS) and not name.startswith('.'))


def get_good_dir(root_dir, object_class):
    return os.path.join(root_dir, object_class, "train", "good")


def get_defect_dirs(root_dir, object_class, defect_type):
    """(결함 이미지 폴더, 마스크 폴더)"""
    base = os.path.join(root_dir, object_class)
    return os.path.join(base, "test", defect_type), os.path.join(base, "ground_truth", defect_type)


def list_defect_types(root_dir, object_class):
    """test/ 아래 결함 종류 목록 ('good' 제외)"""
    test_dir = os.path.join(root_dir, object_class, "test")
    if not os.path.isdir(test_dir):
        return []
    return sorted(name for name in os.listdir(test_dir)
                  if name != "good" and os.path.isdir(os.path.join(test_dir, name)))


def split_defect_files(img_files):
    """
    [논문 반영] Sec. 4 Dataset: 결함 image-mask 쌍의 1/3로 학습, 나머지 2/3의 마스크로 생성·평가.

    파일명순으로 정렬해 앞 N//3장(내림)을 학습용으로 씀. shuffle 없음.
    AnomalyDiffusion 평가 코드의 split(test에서 앞 len//3 제외)과 같은 규칙.

    Returns:
        (train_files, heldout_files)
    """
    ordered = sorted(img_files)
    cut = len(ordered) // 3
    return ordered[:cut], ordered[cut:]


def find_mask_path(mask_dir, img_file):
    """결함 이미지에 대응하는 마스크 경로 (`<base>_mask.png` 우선, 없으면 이름에 base가 들어간 첫 파일, 없으면 None)"""
    stem = os.path.splitext(img_file)[0]
    preferred = os.path.join(mask_dir, f"{stem}_mask.png")
    if os.path.exists(preferred):
        return preferred
    candidates = sorted(name for name in os.listdir(mask_dir) if stem in name)
    return os.path.join(mask_dir, candidates[0]) if candidates else None


def _resize_pair(image, mask, size):
    """이미지와 마스크를 size x size로 (축소는 INTER_AREA, 확대는 INTER_CUBIC, 마스크는 NEAREST)"""
    h, w = image.shape[:2]
    if (h, w) == (size, size):
        return image, mask
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_CUBIC
    return (cv2.resize(image, (size, size), interpolation=interp),
            cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST))


class MVTecDefectDataset(Dataset):
    def __init__(self, root_dir, object_class, transform=None, defect_type=None, target_size=TARGET_SIZE):
        """
        MVTec AD 원본에서 결함 종류별 앞 1/3 image-mask 쌍(학습용)을 모읍니다.

        Args:
            root_dir: MVTec AD 루트 (<root>/<obj>/test/<type> 구조)
            object_class: 객체 이름 (예: 'bottle')
            transform: albumentations 변환 (image, mask를 함께 받음)
            defect_type: 특정 결함 종류만 사용 (예: 'broken_large'). None이면 전체
            target_size: augmentation 전에 모든 이미지를 이 크기로 resize
        """
        self.root_dir = os.path.normpath(root_dir)
        self.object_class = object_class
        self.transform = transform
        self.target_size = target_size

        print(f"Initializing Dataset: root_dir={self.root_dir}, object_class={object_class}")
        self.defect_types = self._select_types(defect_type)
        print(f"Defect types: {self.defect_types}")

        self.images, self.masks = [], []
        for dtype_name in self.defect_types:
            self._collect_pairs(dtype_name)

        print(f"Total loaded: {len(self.images)} train image-mask pairs")
        if not self.images:
            raise RuntimeError("학습할 결함 image-mask 쌍이 없습니다 (결함 이미지가 3장 미만이면 1/3 split 결과가 0장).")

    def _select_types(self, defect_type):
        available = list_defect_types(self.root_dir, self.object_class)
        if not available:
            raise FileNotFoundError(
                f"결함 종류를 찾을 수 없습니다: {os.path.join(self.root_dir, self.object_class, 'test')} "
                f"(MVTec AD 원본 구조인지 확인하세요)")
        if defect_type is None:
            return available
        if defect_type not in available:
            raise ValueError(f"결함 종류 '{defect_type}'가 없습니다. 사용 가능: {available}")
        return [defect_type]

    def _collect_pairs(self, dtype_name):
        img_dir, mask_dir = get_defect_dirs(self.root_dir, self.object_class, dtype_name)
        all_files = list_images(img_dir)
        train_files, heldout_files = split_defect_files(all_files)
        print(f"  {dtype_name}: {len(all_files)}장 → 학습 {len(train_files)} / held-out {len(heldout_files)} (생성용 마스크)")

        has_masks = os.path.isdir(mask_dir)
        for name in train_files:
            mask_path = find_mask_path(mask_dir, name) if has_masks else None
            if mask_path is None:
                print(f"  Warning: No mask found for {dtype_name}/{name}, skipping")
                continue
            self.images.append(os.path.join(img_dir, name))
            self.masks.append(mask_path)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = cv2.cvtColor(cv2.imread(self.images[idx]), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.masks[idx], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0

        # [논문 반영] 먼저 target_size로 맞춘 뒤 x[1.0, 1.125] scale + 원래 크기로 random crop
        image, mask = _resize_pair(image, mask, self.target_size)
        if self.transform:
            out = self.transform(image=image, mask=mask)
            image, mask = out['image'], out['mask']

        return {'image': image, 'mask': mask, 'object_class': self.object_class}


def build_train_transform(size=TARGET_SIZE):
    """[논문 반영] I와 M을 함께 x[1.0, 1.125]로 키운 뒤 size x size로 random crop, 이미지는 [-1, 1] 정규화"""
    return A.Compose([
        A.RandomScale(scale_limit=(0.0, 0.125), p=1.0),
        A.RandomCrop(height=size, width=size),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def get_data_loaders(root_dir, object_class, batch_size=4, defect_type=None, num_workers=4):
    """학습용 DataLoader (MVTec AD 원본, 결함 종류별 앞 1/3)"""
    dataset = MVTecDefectDataset(root_dir=root_dir, object_class=object_class,
                                 transform=build_train_transform(), defect_type=defect_type)

    # 결함 이미지가 batch_size보다 적으면(예: 2장) 복원 추출로 batch를 채움
    sampler = None
    if 0 < len(dataset) < batch_size:
        sampler = RandomSampler(dataset, replacement=True, num_samples=batch_size)
        print(f"[DataLoader] 학습 이미지 {len(dataset)}장 < batch {batch_size} → 복원 추출로 batch 채움")

    return DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                      num_workers=num_workers, pin_memory=True)
