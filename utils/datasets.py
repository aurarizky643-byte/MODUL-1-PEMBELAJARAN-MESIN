from PIL import Image
from torch.utils.data import Dataset
import os

class CustomImageDataset(Dataset):

    def __init__(self,root_dir,transform=None):

        self.root_dir = root_dir
        self.transform = transform

        self.classes = sorted(os.listdir(root_dir))

        self.class_to_idx = {cls:i for i,cls in enumerate(self.classes)}

        self.image_paths = []

        for cls in self.classes:

            folder = os.path.join(root_dir,cls)

            for file in os.listdir(folder):

                path = os.path.join(folder,file)

                self.image_paths.append((path,self.class_to_idx[cls]))

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self,idx):

        path,label = self.image_paths[idx]

        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image,label