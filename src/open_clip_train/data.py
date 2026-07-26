import ast
import json
import logging
import math
import os
import random
import sys
import braceexpand
from dataclasses import dataclass
from multiprocessing import Value

import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets

import webdataset as wds
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, Sampler, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from webdataset.filters import _shuffle
from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None


class CsvDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        images = self.transforms(Image.open(str(self.images[idx])))
        texts = self.tokenize([str(self.captions[idx])])[0]
        return images, texts

class CIFAR100Dataset(datasets.CIFAR100):
    def __init__(self, transform, tokenizer, root, train=True):
        super().__init__(root=root, train=train, transform=transform, download=True)
        self.tokenizer = tokenizer
        self.forget_rule = lambda x: x in [2]
        self.label_names = {
            0: "apple",
            1: "aquarium_fish",
            2: "baby",
            3: "bear",
            4: "beaver",
            5: "bed",
            6: "bee",
            7: "beetle",
            8: "bicycle",
            9: "bottle",
            10: "bowl",
            11: "boy",
            12: "bridge",
            13: "bus",
            14: "butterfly",
            15: "camel",
            16: "can",
            17: "castle",
            18: "caterpillar",
            19: "cattle",
            20: "chair",
            21: "chimpanzee",
            22: "clock",
            23: "cloud",
            24: "cockroach",
            25: "couch",
            26: "crab",
            27: "crocodile",
            28: "cup",
            29: "dinosaur",
            30: "dolphin",
            31: "elephant",
            32: "flatfish",
            33: "forest",
            34: "fox",
            35: "girl",
            36: "hamster",
            37: "house",
            38: "kangaroo",
            39: "keyboard",
            40: "lamp",
            41: "lawn_mower",
            42: "leopard",
            43: "lion",
            44: "lizard",
            45: "lobster",
            46: "man",
            47: "maple_tree",
            48: "motorcycle",
            49: "mountain",
            50: "mouse",
            51: "mushroom",
            52: "oak_tree",
            53: "orange",
            54: "orchid",
            55: "otter",
            56: "palm_tree",
            57: "pear",
            58: "pickup_truck",
            59: "pine_tree",
            60: "plain",
            61: "plate",
            62: "poppy",
            63: "porcupine",
            64: "possum",
            65: "rabbit",
            66: "raccoon",
            67: "ray",
            68: "road",
            69: "rocket",
            70: "rose",
            71: "sea",
            72: "seal",
            73: "shark",
            74: "shrew",
            75: "skunk",
            76: "skyscraper",
            77: "snail",
            78: "snake",
            79: "spider",
            80: "squirrel",
            81: "streetcar",
            82: "sunflower",
            83: "sweet_pepper",
            84: "table",
            85: "tank",
            86: "telephone",
            87: "television",
            88: "tiger",
            89: "tractor",
            90: "train",
            91: "trout",
            92: "tulip",
            93: "turtle",
            94: "wardrobe",
            95: "whale",
            96: "willow_tree",
            97: "wolf",
            98: "woman",
            99: "worm"
        }

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)
        text = self.tokenizer(self.label_names[label])
        flag = self.forget_rule(label)
        return image, text, flag, label

class Flickr30KDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform, tokenizer, train=True):
        super().__init__()
        self.img_labels = pd.read_csv(annotations_file)
        if train:
            self.img_labels = self.img_labels[self.img_labels["split"] == "train"]
        else:
            self.img_labels = self.img_labels[self.img_labels["split"] == "test"]
        self.img_dir = img_dir
        self.transform = transform
        self.tokenizer = tokenizer
        self.forget_rule = lambda x: "dog" in x.lower()


    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_name = self.img_labels.iloc[idx, 3].strip()
        caption = json.loads(self.img_labels.iloc[idx, 0])[0]
        img_path = os.path.join(self.img_dir, img_name)
        image = self.transform(Image.open(img_path).convert("RGB"))
        text = self.tokenizer([caption])
        flag = self.forget_rule(caption)
        label = -1
        # print(caption)
        return image, text, flag, label

class VAWTrainDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform, tokenizer, train=True):
        super().__init__()
        self.data = []
        with open(annotations_file,"r") as f:
            for line in f:
                self.data.append(json.loads(line))
        self.img_dir = img_dir
        self.transform = transform
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]["crop_path"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.img_dir, img_path)
        caption = self.data[idx]["positive_caption"]
        image = self.transform(Image.open(img_path).convert("RGB"))
        text = self.tokenizer([caption])
        flag = self.data[idx]["flag"] == "forget"
        label = -1
        # print(caption)
        return image, text, flag, label

class VAWTrainTriPairDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform, tokenizer, train=True):
        super().__init__()
        self.data = []
        with open(annotations_file,"r") as f:
            for line in f:
                self.data.append(json.loads(line))
        self.img_dir = img_dir
        self.transform = transform
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self._image_path(self.data[idx]["crop_path"])
        caption = self.data[idx]["positive_caption"]
        image = self.transform(Image.open(img_path).convert("RGB"))
        text = self.tokenizer([caption])
        flag = self.data[idx]["flag"] == "forget"
        label = -1
        if flag:
            same_obj_image = self.transform(Image.open(self._image_path(self.data[idx]["same_obj"]["crop_path"])).convert("RGB"))
            same_obj_text = self.tokenizer(self.data[idx]["same_obj"]["positive_caption"])
            same_att_image = self.transform(Image.open(self._image_path(self.data[idx]["same_att"]["crop_path"])).convert("RGB"))
            same_att_text = self.tokenizer(self.data[idx]["same_att"]["positive_caption"])
            return image, text, same_obj_image, same_obj_text, same_att_image, same_att_text, flag, label

        return image, text, image, text, image, text, flag, label

    def _image_path(self, path):
        return path if os.path.isabs(path) else os.path.join(self.img_dir, path)

class VAWVALDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform, tokenizer, train=True):
        super().__init__()
        with open(annotations_file, "r") as f:
            self.data = json.load(f)
        self.img_dir = img_dir
        self.transform = transform
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def get_pair(self, image_name, caption):
        img_path = os.path.join(self.img_dir, image_name)
        image = self.transform(Image.open(img_path).convert("RGB"))
        # print(caption)
        if isinstance(caption, list):
            caption = caption[0]
        text = self.tokenizer([caption])
        return image, text

    def __getitem__(self, idx):
        forget_img = self.data[idx]["sample"]["instance_id"]+".jpg"
        forget_caption = self.data[idx]["sample"]["caption"]
        same_unit_img = self.data[idx]["same_unit_sample"]["instance_id"]+".jpg"
        same_unit_caption = self.data[idx]["same_unit_sample"]["caption"]
        # other_img = self.data[idx]["irr_sample"]["instance_id"]+".jpg"
        # other_caption = self.data[idx]["irr_sample"]["caption"]

        forget_image, forget_text = self.get_pair(forget_img, forget_caption)
        same_unit_image, same_unit_text = self.get_pair(same_unit_img, same_unit_caption)
        # other_image, other_text = self.get_pair(other_img, other_caption)

        # print(caption)
        return forget_image, forget_text, same_unit_image, same_unit_text

class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value

@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def expand_urls(urls, weights=None):
    if weights is None:
        expanded_urls = wds.shardlists.expand_urls(urls)
        return expanded_urls, None
    if isinstance(urls, str):
        urllist = urls.split("::")
        weights = weights.split('::')
        assert len(weights) == len(urllist),\
            f"Expected the number of data components ({len(urllist)}) and weights({len(weights)}) to match."
        weights = [float(weight) for weight in weights]
        all_urls, all_weights = [], []
        for url, weight in zip(urllist, weights):
            expanded_url = list(braceexpand.braceexpand(url))
            expanded_weights = [weight for _ in expanded_url]
            all_urls.extend(expanded_url)
            all_weights.extend(expanded_weights)
        return all_urls, all_weights
    else:
        all_urls = list(urls)
        return all_urls, weights


def get_dataset_size(shards):
    shards_list, _ = expand_urls(shards)
    dir_path = os.path.dirname(shards_list[0])
    sizes_filename = os.path.join(dir_path, 'sizes.json')
    len_filename = os.path.join(dir_path, '__len__')
    if os.path.exists(sizes_filename):
        sizes = json.load(open(sizes_filename, 'r'))
        total_size = sum([int(sizes[os.path.basename(shard)]) for shard in shards_list])
    elif os.path.exists(len_filename):
        # FIXME this used to be eval(open(...)) but that seemed rather unsafe
        total_size = ast.literal_eval(open(len_filename, 'r').read())
    else:
        total_size = None  # num samples undefined
        # some common dataset sizes (at time of authors last download)
        # CC3M (train): 2905954
        # CC12M: 10968539
        # LAION-400M: 407332084
        # LAION-2B (english): 2170337258
    num_shards = len(shards_list)
    return total_size, num_shards


def get_imagenet(args, preprocess_fns, split):
    assert split in ["train", "val", "v2"]
    is_train = split == "train"
    preprocess_train, preprocess_val = preprocess_fns

    if split == "v2":
        from imagenetv2_pytorch import ImageNetV2Dataset
        dataset = ImageNetV2Dataset(location=args.imagenet_v2, transform=preprocess_val)
    else:
        if is_train:
            data_path = args.imagenet_train
            preprocess_fn = preprocess_train
        else:
            data_path = args.imagenet_val
            preprocess_fn = preprocess_val
        assert data_path

        dataset = datasets.ImageFolder(data_path, transform=preprocess_fn)

    if is_train:
        idxs = np.zeros(len(dataset.targets))
        target_array = np.array(dataset.targets)
        k = 50
        for c in range(1000):
            m = target_array == c
            n = len(idxs[m])
            arr = np.zeros(n)
            arr[:k] = 1
            np.random.shuffle(arr)
            idxs[m] = arr

        idxs = idxs.astype('int')
        sampler = SubsetRandomSampler(np.where(idxs)[0])
    else:
        sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=sampler,
    )

    return DataInfo(dataloader=dataloader, sampler=sampler)


def filter_no_caption_or_no_image(sample):
    has_caption = ('txt' in sample)
    has_image = ('png' in sample or 'jpg' in sample or 'jpeg' in sample or 'webp' in sample)
    return has_caption and has_image


def log_and_continue(exn):
    """Call in an exception handler to ignore any exception, issue a warning, and continue."""
    logging.warning(f'Handling webdataset error ({repr(exn)}). Ignoring.')
    return True


def group_by_keys_nothrow(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Return function over iterator that groups key, value pairs into samples.

    :param keys: function that splits the key into key and extension (base_plus_ext)
    :param lcase: convert suffixes to lower case (Default value = True)
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)
        fname, value = filesample["fname"], filesample["data"]
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        # FIXME webdataset version throws if suffix in current_sample, but we have a potential for
        #  this happening in the current LAION400m dataset if a tar ends with same prefix as the next
        #  begins, rare, but can happen since prefix aren't unique across tar files in that dataset
        if current_sample is None or prefix != current_sample["__key__"] or suffix in current_sample:
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample["__url__"])
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_to_samples_nothrow(src, handler=log_and_continue):
    # NOTE this is a re-impl of the webdataset impl with group_by_keys that doesn't throw
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys_nothrow(files, handler=handler)
    return samples


def pytorch_worker_seed(increment=0):
    """get dataloader worker seed from pytorch"""
    worker_info = get_worker_info()
    if worker_info is not None:
        # favour using the seed already created for pytorch dataloader workers if it exists
        seed = worker_info.seed
        if increment:
            # space out seed increments so they can't overlap across workers in different iterations
            seed += increment * max(1, worker_info.num_workers)
        return seed
    # fallback to wds rank based seed
    return wds.utils.pytorch_worker_seed()


_SHARD_SHUFFLE_SIZE = 2000
_SHARD_SHUFFLE_INITIAL = 500
_SAMPLE_SHUFFLE_SIZE = 5000
_SAMPLE_SHUFFLE_INITIAL = 1000


class detshuffle2(wds.PipelineStage):
    def __init__(
            self,
            bufsize=1000,
            initial=100,
            seed=0,
            epoch=-1,
    ):
        self.bufsize = bufsize
        self.initial = initial
        self.seed = seed
        self.epoch = epoch

    def run(self, src):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        rng = random.Random()
        if self.seed < 0:
            # If seed is negative, we use the worker's seed, this will be different across all nodes/workers
            seed = pytorch_worker_seed(epoch)
        else:
            # This seed to be deterministic AND the same across all nodes/workers in each epoch
            seed = self.seed + epoch
        rng.seed(seed)
        return _shuffle(src, self.bufsize, self.initial, rng)


class ResampledShards2(IterableDataset):
    """An iterable dataset yielding a list of urls."""

    def __init__(
        self,
        urls,
        weights=None,
        nshards=sys.maxsize,
        worker_seed=None,
        deterministic=False,
        epoch=-1,
    ):
        """Sample shards from the shard list with replacement.

        :param urls: a list of URLs as a Python list or brace notation string
        """
        super().__init__()
        urls, weights = expand_urls(urls, weights)
        self.urls = urls
        self.weights = weights
        if self.weights is not None:
            assert len(self.urls) == len(self.weights),\
                f"Number of urls {len(self.urls)} and weights {len(self.weights)} should match."
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        """Return an iterator over the shards."""
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        if self.deterministic:
            # reset seed w/ epoch if deterministic
            if self.worker_seed is None:
                # pytorch worker seed should be deterministic due to being init by arg.seed + rank + worker id
                seed = pytorch_worker_seed(epoch)
            else:
                seed = self.worker_seed() + epoch
            self.rng.seed(seed)
        for _ in range(self.nshards):
            if self.weights is None:
                yield dict(url=self.rng.choice(self.urls))
            else:
                yield dict(url=self.rng.choices(self.urls, weights=self.weights, k=1)[0])


def get_wds_dataset(args, preprocess_img, is_train, epoch=0, floor=False, tokenizer=None):
    input_shards = args.train_data if is_train else args.val_data
    assert input_shards is not None
    resampled = getattr(args, 'dataset_resampled', False) and is_train

    num_shards = None
    if is_train:
        if args.train_num_samples is not None:
            num_samples = args.train_num_samples
        else:
            num_samples, num_shards = get_dataset_size(input_shards)
            if not num_samples:
                raise RuntimeError(
                    'Currently, the number of dataset samples must be specified for the training dataset. '
                    'Please specify it via `--train-num-samples` if no dataset length info is present.')
    else:
        # Eval will just exhaust the iterator if the size is not specified.
        num_samples = args.val_num_samples or 0

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc

    if is_train and args.train_data_upsampling_factors is not None:
        assert resampled, "--train_data_upsampling_factors is only supported when sampling with replacement (with --dataset-resampled)."

    if resampled:
        pipeline = [ResampledShards2(
            input_shards,
            weights=args.train_data_upsampling_factors,
            deterministic=True,
            epoch=shared_epoch,
        )]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]

    # at this point we have an iterator over all the shards
    if is_train:
        if not resampled:
            pipeline.extend([
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ])
        pipeline.extend([
            # at this point, we have an iterator over the shards assigned to each worker at each node
            tarfile_to_samples_nothrow,  # wds.tarfile_to_samples(handler=log_and_continue),
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
        ])
    else:
        pipeline.extend([
            wds.split_by_worker,
            # at this point, we have an iterator over the shards assigned to each worker
            wds.tarfile_to_samples(handler=log_and_continue),
        ])
    pipeline.extend([
        wds.select(filter_no_caption_or_no_image),
        wds.decode("pilrgb", handler=log_and_continue),
        wds.rename(image="jpg;png;jpeg;webp", text="txt"),
        wds.map_dict(image=preprocess_img, text=lambda text: tokenizer(text)[0]),
        wds.to_tuple("image", "text"),
        wds.batched(args.batch_size, partial=not is_train)
    ])

    dataset = wds.DataPipeline(*pipeline)

    if is_train:
        if not resampled:
            num_shards = num_shards or len(expand_urls(input_shards)[0])
            assert num_shards >= args.workers * args.world_size, 'number of shards must be >= total workers'
        # roll over and repeat a few samples to get same number of full batches on each node
        round_fn = math.floor if floor else math.ceil
        global_batch_size = args.batch_size * args.world_size
        num_batches = round_fn(num_samples / global_batch_size)
        num_workers = max(1, args.workers)
        num_worker_batches = round_fn(num_batches / num_workers)  # per dataloader worker
        num_batches = num_worker_batches * num_workers
        num_samples = num_batches * global_batch_size
        dataset = dataset.with_epoch(num_worker_batches)  # each worker is iterating over this
    else:
        # last batches are partial, eval is done on single (master) node
        num_batches = math.ceil(num_samples / args.batch_size)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )

    # FIXME not clear which approach is better, with_epoch before vs after dataloader?
    # hoping to resolve via https://github.com/webdataset/webdataset/issues/169
    # if is_train:
    #     # roll over and repeat a few samples to get same number of full batches on each node
    #     global_batch_size = args.batch_size * args.world_size
    #     num_batches = math.ceil(num_samples / global_batch_size)
    #     num_workers = max(1, args.workers)
    #     num_batches = math.ceil(num_batches / num_workers) * num_workers
    #     num_samples = num_batches * global_batch_size
    #     dataloader = dataloader.with_epoch(num_batches)
    # else:
    #     # last batches are partial, eval is done on single (master) node
    #     num_batches = math.ceil(num_samples / args.batch_size)

    # add meta-data to dataloader instance for convenience
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)


def get_csv_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    assert input_filename
    dataset = CsvDataset(
        input_filename,
        preprocess_fn,
        img_key=args.csv_img_key,
        caption_key=args.csv_caption_key,
        sep=args.csv_separator,
        tokenizer=tokenizer
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)

class MU_Collate:
    def __call__(self, batch):
        images = torch.stack([example[0] for example in batch])
        texts = torch.cat([example[1] for example in batch])
        flags = torch.tensor([example[2] for example in batch])
        labels = torch.tensor([example[3] for example in batch])
        # print(labels)
        return images, texts, flags, labels

class MU_TriPair_Collate:
    def __call__(self, batch):
        images = torch.stack([example[0] for example in batch])
        texts = torch.cat([example[1] for example in batch])
        same_obj_images = torch.stack([example[2] for example in batch])
        same_obj_texts = torch.cat([example[3] for example in batch])
        same_att_images = torch.stack([example[4] for example in batch])
        same_att_texts = torch.cat([example[5] for example in batch])
        flags = torch.tensor([example[6] for example in batch])
        labels = torch.tensor([example[7] for example in batch])
        # print(labels)
        images = torch.cat([images, same_obj_images, same_att_images], dim=0)
        texts = torch.cat([texts, same_obj_texts, same_att_texts], dim=0)
        return images, texts, flags, labels

class MU_VAW_Collate:
    def __call__(self, batch):
        forget_image = torch.stack([example[0] for example in batch])
        forget_text = torch.cat([example[1] for example in batch])
        same_unit_image = torch.stack([example[2] for example in batch])
        same_unit_text = torch.cat([example[3] for example in batch])
        # other_image = torch.stack([example[4] for example in batch])
        # other_text = torch.cat([example[5] for example in batch])
        # print(labels)
        return forget_image, forget_text, same_unit_image, same_unit_text


def get_cifar_dataset(args, preprocess_img, is_train, epoch=0,tokenizer=None):
    image_root = args.train_image_root if is_train else args.val_image_root
    image_root = image_root or args.cache_dir or "./data"
    dataset = CIFAR100Dataset(root=image_root, transform=preprocess_img, train=is_train, tokenizer=tokenizer)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
        collate_fn=MU_Collate()
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)

def get_flickr30k_dataset(args, preprocess_img, is_train, epoch=0, tokenizer=None):
    if is_train:
        anno_path = args.train_data
    else:
        anno_path = args.val_data

    image_root = args.train_image_root if is_train else args.val_image_root
    dataset = Flickr30KDataset(annotations_file=anno_path, img_dir=image_root, transform=preprocess_img, train=is_train, tokenizer=tokenizer)

    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
        collate_fn=MU_Collate()
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)

def get_vaw_dataset(args, preprocess_img, is_train, epoch=0, tokenizer=None):
    if is_train:
        anno_path = args.train_data
        if not args.aitf:
            dataset = VAWTrainDataset(annotations_file=anno_path, img_dir=args.train_image_root, transform=preprocess_img, tokenizer=tokenizer)
        else:
            dataset = VAWTrainTriPairDataset(annotations_file=anno_path, img_dir=args.train_image_root, transform=preprocess_img, tokenizer=tokenizer)
    else:
        anno_path = args.val_data
        dataset = VAWVALDataset(annotations_file=anno_path, img_dir=args.val_image_root, transform=preprocess_img, tokenizer=tokenizer)

    num_samples = len(dataset)

    if is_train:
        sampler = DistributedConflictFreeSampler(dataset,args.batch_size) if args.distributed and is_train else ConflictFreeSampler(dataset,args.batch_size)
        if not args.aitf:
            collator = MU_Collate()
        else:
            collator = MU_TriPair_Collate()
        shuffle = is_train and sampler is None
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=True,
            sampler=sampler,
            drop_last=is_train,
            collate_fn=collator
        )
    else:
        sampler = DistributedSampler(dataset) if args.distributed else None
        shuffle = False
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=True,
            sampler=sampler,
            drop_last=is_train,
            collate_fn=MU_VAW_Collate()
        )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)

class DistributedConflictFreeSampler(Sampler):
    def __init__(self, dataset, batch_size, num_replicas=None, rank=None,
                 shuffle=True, drop_last=False, attr_iou_threshold=0.6):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package")
            rank = torch.distributed.get_rank()

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.attr_iou_threshold = attr_iou_threshold
        self.num_replicas = num_replicas
        self.rank = rank

        self.indices = list(range(len(dataset)))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _generate_order(self):
        if self.shuffle:
            random.seed(self.epoch)
            random.shuffle(self.indices)

        result = []
        batch, used_image_ids, used_samples = [], set(), []
        pending = []

        def try_add(idx, batch, used_image_ids, used_samples):
            sample = self.dataset.data[idx]
            image_id = sample["image_id"]
            obj_name = sample["object_name"]
            attrs = sample["positive_attributes"]
            flag = sample["flag"] == "forget"

            if not flag:

                if image_id in used_image_ids:
                    return False


                for prev in used_samples:
                    if prev["object_name"] == obj_name:
                        iou = jaccard_iou(attrs, prev["positive_attributes"])
                        if iou > self.attr_iou_threshold:
                            return False

            batch.append(idx)
            used_image_ids.add(image_id)
            used_samples.append(sample)
            return True

        for idx in self.indices:
            if not try_add(idx, batch, used_image_ids, used_samples):
                pending.append(idx)

            if len(batch) == self.batch_size:
                result.extend(batch)
                batch, used_image_ids, used_samples = [], set(), []

                new_pending = []
                for p in pending:
                    if not try_add(p, batch, used_image_ids, used_samples):
                        new_pending.append(p)
                pending = new_pending

        if len(batch) > 0:
            result.extend(batch)

        if self.drop_last:
            remainder = len(result) % self.batch_size
            if remainder > 0:
                result = result[:-remainder]

        return result

    def __iter__(self):
        order = self._generate_order()


        total_size = len(order)
        per_rank = math.ceil(total_size / self.num_replicas)

        # pad
        if total_size < per_rank * self.num_replicas:
            order = order + order[: (per_rank * self.num_replicas - total_size)]


        rank_order = order[self.rank :: self.num_replicas]

        return iter(rank_order)

    def __len__(self):
        order = self._generate_order()
        total_size = len(order)
        per_rank = math.ceil(total_size / self.num_replicas)
        return per_rank



def jaccard_iou(set1, set2):
    set1, set2 = set(set1), set(set2)
    inter = len(set1 & set2)
    union = len(set1 | set2)
    return inter / union if union > 0 else 0.0


class ConflictFreeSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, drop_last=False, attr_iou_threshold=0.6):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.attr_iou_threshold = attr_iou_threshold
        self.indices = list(range(len(dataset)))
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _generate_order(self):
        if self.shuffle:
            random.seed(self.epoch)
            random.shuffle(self.indices)

        result = []
        batch, used_image_ids, used_samples = [], set(), []
        pending = []

        def try_add(idx, batch, used_image_ids, used_samples):
            sample = self.dataset.data[idx]
            image_id = sample["image_id"]
            obj_name = sample["object_name"]
            attrs = sample["positive_attributes"]


            if image_id in used_image_ids:
                return False


            for prev in used_samples:
                if prev["object_name"] == obj_name:
                    iou = jaccard_iou(attrs, prev["positive_attributes"])
                    if iou > self.attr_iou_threshold:
                        return False


            batch.append(idx)
            used_image_ids.add(image_id)
            used_samples.append(sample)
            return True


        for idx in self.indices:
            if not try_add(idx, batch, used_image_ids, used_samples):
                pending.append(idx)

            if len(batch) == self.batch_size:
                result.extend(batch)

                batch, used_image_ids, used_samples = [], set(), []

                new_pending = []
                for p in pending:
                    if not try_add(p, batch, used_image_ids, used_samples):
                        new_pending.append(p)
                pending = new_pending


        if len(batch) > 0:
            result.extend(batch)


        if self.drop_last:
            remainder = len(result) % self.batch_size
            if remainder > 0:
                result = result[:-remainder]

        return result

    def __iter__(self):
        return iter(self._generate_order())

    def __len__(self):
        order = self._generate_order()
        return len(order)

class SyntheticDataset(Dataset):

    def __init__(
            self,
            transform=None,
            image_size=(224, 224),
            caption="Dummy caption",
            dataset_size=100,
            tokenizer=None,
    ):
        self.transform = transform
        self.image_size = image_size
        self.caption = caption
        self.image = Image.new('RGB', image_size)
        self.dataset_size = dataset_size

        self.preprocess_txt = lambda text: tokenizer(text)[0]

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if self.transform is not None:
            image = self.transform(self.image)
        return image, self.preprocess_txt(self.caption)


def get_synthetic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    image_size = preprocess_fn.transforms[0].size
    dataset = SyntheticDataset(
        transform=preprocess_fn, image_size=image_size, dataset_size=args.train_num_samples, tokenizer=tokenizer)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_dataset_fn(data_path, dataset_type):
    if dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == "csv":
        return get_csv_dataset
    elif dataset_type == "synthetic":
        return get_synthetic_dataset
    elif dataset_type == "auto":
        ext = data_path.split('.')[-1]
        if ext in ['csv', 'tsv']:
            return get_csv_dataset
        elif ext in ['tar']:
            return get_wds_dataset
        else:
            raise ValueError(
                f"Tried to figure out dataset type, but failed for extension {ext}.")
    elif dataset_type == "cifar":
        return get_cifar_dataset
    elif dataset_type == "flickr30k":
        return get_flickr30k_dataset
    elif dataset_type == "vaw":
        return get_vaw_dataset
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def get_data(args, preprocess_fns, epoch=0, tokenizer=None):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}

    if args.train_data or args.dataset_type == "synthetic":
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, args.dataset_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)

    if args.imagenet_val is not None:
        data["imagenet-val"] = get_imagenet(args, preprocess_fns, "val")

    if args.imagenet_v2 is not None:
        data["imagenet-v2"] = get_imagenet(args, preprocess_fns, "v2")

    return data

# if __name__ == "__main__":
#     dataset = CIFAR100Dataset()
