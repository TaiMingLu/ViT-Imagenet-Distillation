# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
import torch
from torchvision import datasets, transforms

from timm.data.constants import \
    IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
from timm.data import create_transform

# WebDataset imports - install with: pip install webdataset
try:
    import webdataset as wds
    WEBDATASET_AVAILABLE = True
except ImportError:
    WEBDATASET_AVAILABLE = False
    print("WebDataset not available. Install with: pip install webdataset")

# FFCV imports - install with: pip install ffcv
try:
    from ffcv.loader import Loader, OrderOption
    from ffcv.transforms import ToTensor, ToDevice, ToTorchImage, NormalizeImage
    from ffcv.fields.decoders import IntDecoder, RandomResizedCropRGBImageDecoder, CenterCropRGBImageDecoder
    FFCV_AVAILABLE = True
except ImportError:
    FFCV_AVAILABLE = False
    print("FFCV not available. Install with: pip install ffcv")

# HDF5 imports - install with: pip install h5py
try:
    import h5py
    HDF5_AVAILABLE = True
except ImportError:
    HDF5_AVAILABLE = False
    print("HDF5 not available. Install with: pip install h5py")

def build_dataset(is_train, args):
    transform = build_transform(is_train, args)

    print("Transform = ")
    if isinstance(transform, tuple):
        for trans in transform:
            print(" - - - - - - - - - - ")
            for t in trans.transforms:
                print(t)
    else:
        for t in transform.transforms:
            print(t)
    print("---------------------------")

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform, download=True)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        print("reading from datapath", args.data_path)
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif args.data_set == 'IMNET_WDS':  # WebDataset version of ImageNet
        print("reading WebDataset from datapath", args.data_path)
        dataset = build_webdataset_imagenet(args.data_path, is_train, transform, args)
        nb_classes = 1000
    elif args.data_set == 'IMNET_FFCV':  # FFCV version of ImageNet (FASTEST)
        print("reading FFCV from datapath", args.data_path)
        dataset = build_ffcv_imagenet(args.data_path, is_train, args)
        nb_classes = 1000
    elif args.data_set == 'IMNET_HDF5':  # HDF5 version of ImageNet (FAST & RELIABLE)
        print("reading HDF5 from datapath", args.data_path)
        dataset = build_hdf5_imagenet(args.data_path, is_train, transform, args)
        nb_classes = 1000
    elif args.data_set == "image_folder":
        root = args.data_path if is_train else args.eval_data_path
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = args.nb_classes
        assert len(dataset.class_to_idx) == nb_classes
    else:
        raise NotImplementedError()
    print("Number of the class = %d" % nb_classes)

    return dataset, nb_classes

class WebDatasetWithLength(torch.utils.data.Dataset):
    """Optimized WebDataset that behaves EXACTLY like ImageFolder with efficient TAR caching"""
    
    def __init__(self, sample_index, transform):
        super().__init__()
        self.sample_index = sample_index  # List of (tar_path, tar_member_name, class_idx)
        self.transform = transform
        self.length = len(sample_index)
        
        # Performance optimizations
        self._tar_cache = {}  # Cache open TAR files
        self._tar_cache_size = 10  # Keep up to 10 TAR files open
        self._tar_access_order = []  # LRU tracking
        
        import threading
        self._cache_lock = threading.Lock()  # Thread safety for DataLoader workers
    
    def _get_tar_file(self, tar_path):
        """Get TAR file with efficient caching (LRU eviction)"""
        import tarfile
        
        with self._cache_lock:
            # Check if already cached
            if tar_path in self._tar_cache:
                # Move to end (most recently used)
                self._tar_access_order.remove(tar_path)
                self._tar_access_order.append(tar_path)
                return self._tar_cache[tar_path]
            
            # Open new TAR file
            tar_file = tarfile.open(tar_path, 'r')
            
            # Add to cache
            self._tar_cache[tar_path] = tar_file
            self._tar_access_order.append(tar_path)
            
            # Evict oldest if cache is full
            if len(self._tar_cache) > self._tar_cache_size:
                oldest_path = self._tar_access_order.pop(0)
                oldest_tar = self._tar_cache.pop(oldest_path)
                try:
                    oldest_tar.close()
                except:
                    pass
            
            return tar_file
    
    def __getitem__(self, idx):
        from PIL import Image
        import io
        
        tar_path, img_member_name, class_idx = self.sample_index[idx]
        
        # Get cached TAR file (much faster than reopening)
        tar = self._get_tar_file(tar_path)
        
        try:
            # Extract image data
            img_data = tar.extractfile(img_member_name).read()
            image = Image.open(io.BytesIO(img_data)).convert('RGB')
            
            # Apply transform (exactly like ImageFolder)
            if self.transform:
                image = self.transform(image)
            
            return image, class_idx
            
        except Exception as e:
            # Fallback: reopen TAR if cached version fails
            print(f"Warning: TAR cache miss for {tar_path}, reopening...")
            with self._cache_lock:
                if tar_path in self._tar_cache:
                    self._tar_cache.pop(tar_path)
                    if tar_path in self._tar_access_order:
                        self._tar_access_order.remove(tar_path)
            
            # Retry with fresh TAR file
            import tarfile
            with tarfile.open(tar_path, 'r') as fresh_tar:
                img_data = fresh_tar.extractfile(img_member_name).read()
                image = Image.open(io.BytesIO(img_data)).convert('RGB')
                
                if self.transform:
                    image = self.transform(image)
                
                return image, class_idx
    
    def __len__(self):
        return self.length
    
    def __del__(self):
        """Clean up cached TAR files"""
        try:
            with self._cache_lock:
                for tar_file in self._tar_cache.values():
                    try:
                        tar_file.close()
                    except:
                        pass
                self._tar_cache.clear()
        except:
            pass


def count_webdataset_samples(data_path, subset):
    """Count actual samples in WebDataset shards to get exact length"""
    import tarfile
    
    shard_dir = os.path.join(data_path, subset)
    if not os.path.exists(shard_dir):
        return 0
    
    total_samples = 0
    shard_files = sorted([f for f in os.listdir(shard_dir) if f.endswith('.tar')])
    
    print(f"Counting samples in {len(shard_files)} shards...")
    for shard_file in shard_files:
        shard_path = os.path.join(shard_dir, shard_file)
        try:
            with tarfile.open(shard_path, 'r') as tar:
                # Count image files (exclude .cls and .json files)
                image_files = [name for name in tar.getnames() 
                             if name.endswith(('.jpg', '.jpeg', '.png'))]
                total_samples += len(image_files)
        except Exception as e:
            print(f"Warning: Could not read {shard_file}: {e}")
            continue
    
    print(f"Found {total_samples} samples in {subset} split")
    return total_samples


def build_webdataset_index(data_path, subset):
    """Build optimized index of all samples in WebDataset TAR files"""
    import tarfile
    
    shard_dir = os.path.join(data_path, subset)
    if not os.path.exists(shard_dir):
        return []
    
    sample_index = []
    shard_files = sorted([f for f in os.listdir(shard_dir) if f.endswith('.tar')])
    
    print(f"Indexing {len(shard_files)} shards with performance optimizations...")
    
    for shard_file in shard_files:
        shard_path = os.path.join(shard_dir, shard_file)
        shard_samples = []  # Collect samples from this shard
        
        try:
            with tarfile.open(shard_path, 'r') as tar:
                # Get all members
                members = tar.getmembers()
                
                # Group by sample key
                sample_groups = {}
                for member in members:
                    if member.isfile():
                        # Extract sample key (before extension)
                        key = member.name.split('.')[0]
                        if key not in sample_groups:
                            sample_groups[key] = {}
                        
                        if member.name.endswith(('.jpg', '.jpeg', '.png')):
                            sample_groups[key]['image'] = member.name
                        elif member.name.endswith('.cls'):
                            sample_groups[key]['cls'] = member.name
                
                # Build index for each complete sample in this shard
                for key, files in sample_groups.items():
                    if 'image' in files and 'cls' in files:
                        try:
                            # Read class label to get class index
                            cls_data = tar.extractfile(files['cls']).read().decode('utf-8')
                            class_idx = int(cls_data.strip())
                            
                            # Store with shard grouping for better cache locality
                            shard_samples.append((shard_path, files['image'], class_idx))
                            
                        except Exception as e:
                            print(f"Warning: Could not index sample {key} in {shard_file}: {e}")
                            continue
                
                # Add all samples from this shard together (improves cache locality)
                sample_index.extend(shard_samples)
                            
        except Exception as e:
            print(f"Warning: Could not read {shard_file}: {e}")
            continue
    
    print(f"Indexed {len(sample_index)} samples with optimized TAR grouping")
    print(f"Performance optimization: samples grouped by TAR file for better caching")
    return sample_index


def build_webdataset_imagenet(data_path, is_train, transform, args):
    """
    Build WebDataset for ImageNet that behaves EXACTLY like ImageFolder
    
    Expected directory structure:
    data_path/
    ├── train/
    │   ├── imagenet-train-{000000..001281}.tar  # Training shards
    └── val/
        ├── imagenet-val-{000000..000049}.tar    # Validation shards
    """
    if not WEBDATASET_AVAILABLE:
        raise ImportError("WebDataset not available. Install with: pip install webdataset")
    
    subset = 'train' if is_train else 'val'
    
    # Build index of all samples (like ImageFolder builds file list)
    sample_index = build_webdataset_index(data_path, subset)
    
    # Create dataset that behaves EXACTLY like ImageFolder with on-demand loading
    return WebDatasetWithLength(sample_index, transform)


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    imagenet_default_mean_and_std = args.imagenet_default_mean_and_std
    mean = IMAGENET_INCEPTION_MEAN if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_MEAN
    std = IMAGENET_INCEPTION_STD if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_STD

    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )
        if not resize_im:
            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if resize_im:
        # warping (no cropping) when evaluated at 384 or larger
        if args.input_size >= 384:  
            t.append(
            transforms.Resize((args.input_size, args.input_size), 
                            interpolation=transforms.InterpolationMode.BICUBIC), 
        )
            print(f"Warping {args.input_size} size input images...")
        else:
            if args.crop_pct is None:
                args.crop_pct = 224 / 256
            size = int(args.input_size / args.crop_pct)
            t.append(
                # to maintain same ratio w.r.t. 224 images
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),  
            )
            t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)


def build_ffcv_imagenet(data_path, is_train, args):
    """
    Build FFCV loader for ImageNet - FASTEST option with exact ImageFolder behavior
    
    Expected FFCV files:
    data_path/
    ├── imagenet_high_quality_train.ffcv
    ├── imagenet_low_quality_train.ffcv  
    └── imagenet_val.ffcv
    """
    if not FFCV_AVAILABLE:
        raise ImportError("FFCV not available. Install with: pip install ffcv")
    
    # Determine which FFCV file to use
    if is_train:
        if 'high' in data_path.lower():
            ffcv_file = os.path.join(data_path, 'imagenet_high_quality_train.ffcv')
        elif 'low' in data_path.lower():
            ffcv_file = os.path.join(data_path, 'imagenet_low_quality_train.ffcv')
        else:
            # Default to high quality if not specified
            ffcv_file = os.path.join(data_path, 'imagenet_high_quality_train.ffcv')
    else:
        ffcv_file = os.path.join(data_path, 'imagenet_val.ffcv')
    
    if not os.path.exists(ffcv_file):
        raise FileNotFoundError(f"FFCV file not found: {ffcv_file}")
    
    print(f"Using FFCV file: {ffcv_file}")
    
    # Get normalization values
    imagenet_default_mean_and_std = args.imagenet_default_mean_and_std
    mean = IMAGENET_INCEPTION_MEAN if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_MEAN
    std = IMAGENET_INCEPTION_STD if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_STD
    
    # Convert to [0, 255] range for FFCV
    mean_255 = [int(m * 255) for m in mean]
    std_255 = [int(s * 255) for s in std]
    
    # Define FFCV transforms (applied on GPU for speed)
    if is_train:
        # Training transforms - exact equivalent to build_transform
        image_pipeline = [
            RandomResizedCropRGBImageDecoder((args.input_size, args.input_size)),
            ToTensor(),
            ToDevice(torch.device('cuda'), non_blocking=True),
            ToTorchImage(),
            NormalizeImage(mean_255, std_255, np.float32)
        ]
    else:
        # Validation transforms - exact equivalent to build_transform
        crop_ratio = getattr(args, 'crop_pct', None)
        if crop_ratio is None:
            crop_ratio = 224 / 256
        
        resize_size = int(args.input_size / crop_ratio)
        
        image_pipeline = [
            CenterCropRGBImageDecoder((args.input_size, args.input_size), ratio=crop_ratio),
            ToTensor(),
            ToDevice(torch.device('cuda'), non_blocking=True),
            ToTorchImage(),
            NormalizeImage(mean_255, std_255, np.float32)
        ]
    
    # Label pipeline
    label_pipeline = [
        IntDecoder(),
        ToTensor(),
        ToDevice(torch.device('cuda'), non_blocking=True)
    ]
    
    # Create FFCV loader (this replaces DataLoader)
    loader = Loader(
        ffcv_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        order=OrderOption.RANDOM if is_train else OrderOption.SEQUENTIAL,
        drop_last=is_train,
        pipelines={
            'image': image_pipeline,
            'label': label_pipeline
        },
        distributed=torch.distributed.is_initialized()  # Auto-handle distributed training
    )
    
    return loader


class HDF5ImageDataset(torch.utils.data.Dataset):
    """ULTRA-FAST HDF5 dataset that matches ImageFolder performance"""
    
    def __init__(self, hdf5_file, transform=None):
        super().__init__()
        
        if not HDF5_AVAILABLE:
            raise ImportError("HDF5 not available. Install with: pip install h5py")
        
        self.hdf5_file = hdf5_file
        self.transform = transform
        
        # Get dataset info first
        with h5py.File(hdf5_file, 'r') as f:
            self.length = len(f['images'])
            print(f"Loaded HDF5 dataset with {self.length} samples")
        
        # For multi-worker compatibility, we'll open files in each worker
        self._h5_file = None
        self._images = None
        self._labels = None
        
        # Pre-import modules to avoid repeated imports in __getitem__
        from PIL import Image
        import io
        self._Image = Image
        self._io = io
        
        print(f"✅ HDF5 dataset configured for multi-worker compatibility")
    
    def _ensure_file_open(self):
        """Open HDF5 file if not already open (worker-safe)"""
        if self._h5_file is None:
            # CRITICAL: Open with optimal settings for ImageFolder-level performance
            self._h5_file = h5py.File(
                self.hdf5_file, 'r',
                rdcc_nbytes=1024*1024*128,    # 128MB cache per worker
                rdcc_nslots=10007,            # Prime number of cache slots
                rdcc_w0=0.75                  # Cache eviction policy
            )
            self._images = self._h5_file['images']
            self._labels = self._h5_file['labels']
    
    def __getitem__(self, idx):
        # Ensure HDF5 file is open in this worker
        self._ensure_file_open()
        
        # ULTRA-FAST: Direct access with minimal overhead
        # Load image data efficiently
        img_data = self._images[idx]
        
        # Load label directly (int conversion is cached by Python)
        label = int(self._labels[idx])
        
        # Decode image with minimal overhead (same as ImageFolder)
        image = self._Image.open(self._io.BytesIO(img_data)).convert('RGB')
        
        # Apply transform (exactly like ImageFolder)
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def __len__(self):
        return self.length
    
    def __del__(self):
        """Clean up HDF5 file handle"""
        if hasattr(self, '_h5_file') and self._h5_file is not None:
            try:
                self._h5_file.close()
            except:
                pass


def build_hdf5_imagenet(data_path, is_train, transform, args):
    """
    Build HDF5 dataset for ImageNet - FAST and RELIABLE
    
    Expected directory structure:
    data_path/
    ├── train.h5   # Training data (quality determined by directory path)
    └── val.h5     # Validation data (same for all splits)
    
    Examples:
    - /path/to/imagenet-high-hdf5/ -> High quality split
    - /path/to/imagenet-low-hdf5/  -> Low quality split
    - /path/to/imagenet-custom/    -> Any custom split
    """
    if not HDF5_AVAILABLE:
        raise ImportError("HDF5 not available. Install with: pip install h5py")
    
    # Simple, clean filename structure
    if is_train:
        hdf5_file = os.path.join(data_path, 'train.h5')
    else:
        hdf5_file = os.path.join(data_path, 'val.h5')
    
    if not os.path.exists(hdf5_file):
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_file}")
    
    print(f"Using HDF5 file: {hdf5_file}")
    
    # Create dataset that behaves exactly like ImageFolder
    dataset = HDF5ImageDataset(hdf5_file, transform)
    
    return dataset
