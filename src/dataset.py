import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np

class RadarCameraDataset(Dataset):
    """
    Dataset class handling paired 4D Radar Point Clouds (RPC) and Monocular RGB frames.
    Implements power scaling, online cropping, and resizing to specific target resolutions.
    """
    def __init__(self, data_dir: str, num_points: int = 512, target_res: int = 512, split: str = "train"):
        super().__init__()
        self.data_dir = data_dir
        self.num_points = num_points
        self.target_res = target_res
        
        # 1. Discover paired files
        rgb_files = sorted([f for f in os.listdir(os.path.join(data_dir, "images")) if f.endswith(".png")])
        rpc_files = sorted([f for f in os.listdir(os.path.join(data_dir, "conditions")) if f.endswith(".npy")])
        
        # Ensure we only use samples that exist in both folders (base filenames match)
        rgb_names = {os.path.splitext(f)[0] for f in rgb_files}
        rpc_names = {os.path.splitext(f)[0] for f in rpc_files}
        common_names = sorted(list(rgb_names.intersection(rpc_names)))
        
        if len(common_names) == 0:
            raise RuntimeError(f"No paired data found in {data_dir}. Ensure rgb/*.png and rpc/*.npy exist.")

        # 2. 8:1 Train/Val Split (approx 88.8% train, 11.2% val)
        # We use a fixed seed for reproducibility across processes in DDP
        np.random.seed(42)
        indices = np.arange(len(common_names))
        np.random.shuffle(indices)
        
        split_idx = int(len(common_names) * 8 / 9)
        if split == "train":
            self.file_names = [common_names[i] for i in indices[:split_idx]]
        else:
            self.file_names = [common_names[i] for i in indices[split_idx:]]

        print(f"[{split}] dataset initialized with {len(self.file_names)} samples.")

        self.rgb_transforms = transforms.Compose([
            transforms.Resize((self.target_res, self.target_res)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, idx: int) -> dict:
        """
        Retrieves the item at the specified index from disk.
        """
        base_name = self.file_names[idx]
        
        # Load RGB
        img_path = os.path.join(self.data_dir, "images", f"{base_name}.png")
        img = Image.open(img_path).convert('RGB')
        
        # 1. Online center/left crop: Left-half (1280 x 720)
        # Assuming original is 2560x720, we take the left half
        left_crop = img.crop((0, 0, 1280, 720))
        
        # 2. Dynamically resize and normalize
        rgb_tensor = self.rgb_transforms(left_crop)

        # Load RPC
        rpc_path = os.path.join(self.data_dir, "conditions", f"{base_name}.npy")
        rpc_np = np.load(rpc_path) # [N, 11]
        
        # 3. Extract x, y, z, pw, dop from indices 3, 4, 5, 6, 7
        # And ensure we have exactly self.num_points via sampling/padding
        if rpc_np.shape[0] >= self.num_points:
            choice = np.random.choice(rpc_np.shape[0], self.num_points, replace=False)
            rpc_np = rpc_np[choice]
        else:
            padding = np.zeros((self.num_points - rpc_np.shape[0], 11))
            rpc_np = np.concatenate([rpc_np, padding], axis=0)
            
        rpc = torch.from_numpy(rpc_np).float()
        rpc_extracted = rpc[:, 3:8] # x, y, z, pw, dop

        # 4. Decibel-scale log transform on power (index 3 of extracted)
        p = rpc_extracted[:, 3]
        p_clamped = torch.clamp(p, min=1.0)
        p_tilde = 10.0 * torch.log10(p_clamped)
        rpc_extracted[:, 3] = p_tilde

        return {
            "pixel_values": rgb_tensor,
            "radar_condition": rpc_extracted
        }
