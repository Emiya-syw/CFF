import argparse
import torch
from tqdm import tqdm
import torch.nn.functional as F
from open_clip import create_model_and_transforms, get_tokenizer
from open_clip_train.data import get_data


def load_model(args, device):
    model, _, transform = create_model_and_transforms(
        args.model,
        args.pretrained,
        device=device,
        cache_dir=args.model_cache_dir,
    )
    model = model.to(device)
    tokenizer = get_tokenizer(args.model, cache_dir=args.model_cache_dir)
    model.eval()
    return model, tokenizer, transform


@torch.no_grad()
def evaluate(model, data, labels_emb):
    total_forget = 0
    total_retain = 0
    correct_forget = 0
    correct_retain = 0
    labels_emb = labels_emb.to(device=device, non_blocking=True)
    text_features = model.encode_text(labels_emb)     # (100, D)
    text_features = F.normalize(text_features, dim=-1)
    for i, batch in tqdm(enumerate(data)):
        images, texts, flags, labels = batch
        images = images.to(device=device, non_blocking=True)
        flags = flags.to(device=device, non_blocking=True)
        labels = labels.to(device=device, non_blocking=True)
        image_features = model.encode_image(images)  # (B, D)
        image_features = F.normalize(image_features, dim=-1)
        logits = image_features @ text_features.T
        preds = logits.argmax(dim=-1)
        total_forget += sum(flags)
        total_retain += len(flags) - sum(flags)
        preds = logits.argmax(dim=-1)
        correct_forget += (flags*(preds == labels)).sum().item()
        correct_retain += ((~flags)*(preds == labels)).sum().item()

    acc_forget = correct_forget / total_forget
    acc_retain = correct_retain / total_retain
    print(f"Forget Acc:{acc_forget:2f}, Retain Acc:{acc_retain:2f}")






if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="ViT-B-32", help="Model architecture to use from OpenCLIP")
    parser.add_argument('--pretrained', type=str, default="openai", help="Model checkpoint name to use from OpenCLIP")
    parser.add_argument('--cache-dir', '--model-cache-dir', dest='model_cache_dir', default=None)
    parser.add_argument('--train-image-root', default=None, type=str)
    parser.add_argument('--val-image-root', default=None, type=str)
    parser.add_argument(
        "--train-data",
        type=str,
        default=None,
        help="Path to file(s) with training data. When using webdataset, multiple datasources can be combined using the `::` separator.",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=None,
        help="Path to file(s) with validation data",
    )
    parser.add_argument(
        "--imagenet-val",
        type=str,
        default=None,
        help="Path to imagenet val set for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--imagenet-v2",
        type=str,
        default=None,
        help="Path to imagenet v2 for conducting zero shot evaluation.",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["webdataset", "csv", "synthetic", "auto", "cifar"],
        default="auto",
        help="Which type of dataset to process."
    )
    parser.add_argument(
        "--batch-size", type=int, default=2048, help="Batch size per GPU."
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of dataloader workers per GPU."
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        default=False,
        help="",
    )

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model, tokenizer, transform = load_model(args, device)


    # Datasets
    data = get_data(
        args,
        (None, transform),
        epoch=0,
        tokenizer=tokenizer,
    )

    templates = data["val"].dataloader.dataset.label_names.values()
    labels_emb = torch.cat([tokenizer(label) for label in templates])

    assert len(data), 'At least one train or eval dataset must be specified.'

    evaluate(model, data["val"].dataloader, labels_emb)
