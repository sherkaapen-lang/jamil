import os
import shutil
import kagglehub

def download_and_prepare_dataset():
    print("Downloading MIT Indoor 67 dataset via kagglehub...")
    download_path = kagglehub.dataset_download("lash45/mit-indoor67-80-20")
    dataset_root = './dataset'
    shutil.rmtree(dataset_root, ignore_errors=True)
    os.makedirs(dataset_root, exist_ok=True)

    # Copy files
    for item in os.listdir(download_path):
        s = os.path.join(download_path, item)
        d = os.path.join(dataset_root, item)
        if os.path.isdir(s):
            shutil.copytree(s, d, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)

    # Un-nest train and test folders if needed
    for split in ['train', 'test']:
        nested = os.path.join(dataset_root, split, split)
        if os.path.exists(nested):
            temp = os.path.join(dataset_root, f'{split}_temp')
            shutil.move(nested, temp)
            shutil.rmtree(os.path.join(dataset_root, split))
            shutil.move(temp, os.path.join(dataset_root, split))
    
    print("Dataset prepared successfully!")

if __name__ == '__main__':
    download_and_prepare_dataset()
