import argparse
import torch
from tqdm import tqdm
import torch.nn.functional as F
from open_clip import create_model_and_transforms, get_tokenizer
from open_clip_train.data import get_data
from typing import Dict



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


def extract_embeddings(model, dataloader, device):
    """
    Extracts image and text embeddings from a given model.

    Args:
        model (nn.Module): The trained model with processor and CLIP model.
        dataloader (DataLoader): Data loader.
        device (torch.device): Device to run inference on.

    Returns:
        Tuple[Tensor, Tensor, List]: Image embeddings, text embeddings, and forget flags.
    """
    image_embeddings = []
    text_embeddings = []
    all_flags = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting Embeddings"):
            images, texts, flags, _ = batch
            images = images.to(device=device, non_blocking=True)
            texts = texts.to(device=device, non_blocking=True)
            image_features = model.encode_image(images)  # (B, D)
            image_features = F.normalize(image_features, dim=-1)
            text_features = model.encode_text(texts)     # (100, D)
            text_features = F.normalize(text_features, dim=-1)
            image_embeddings.append(image_features.cpu())
            text_embeddings.append(text_features.cpu())
            all_flags.extend(list(flags))

    image_embeddings = torch.cat(image_embeddings, dim=0)
    text_embeddings = torch.cat(text_embeddings, dim=0)
    return image_embeddings, text_embeddings, all_flags


def compute_similarity_matrix_in_batches(
    query_embeddings, gallery_embeddings, device, batch_size=1024
):
    """
    Computes similarity matrix in batches to reduce memory usage.

    Args:
        query_embeddings (Tensor): Embeddings of queries (e.g., images or texts).
        gallery_embeddings (Tensor): Embeddings to compare against.
        device (torch.device): Device to compute on.
        batch_size (int): Batch size for processing.

    Returns:
        Tensor: Full similarity matrix.
    """
    num_queries = query_embeddings.size(0)
    num_gallery = gallery_embeddings.size(0)
    similarity_matrix = torch.zeros((num_queries, num_gallery))

    for i in tqdm(
        range(0, num_queries, batch_size), desc="Computing Similarity Matrix"
    ):
        query_batch = query_embeddings[i : i + batch_size].to(device)
        similarities = []
        for j in range(0, num_gallery, batch_size):
            gallery_batch = gallery_embeddings[j : j + batch_size].to(device)
            sim = query_batch @ gallery_batch.t()
            similarities.append(sim.cpu())
            del gallery_batch
            torch.cuda.empty_cache()
        similarities = torch.cat(similarities, dim=1)
        similarity_matrix[i : i + batch_size] = similarities
        del query_batch
        torch.cuda.empty_cache()

    return similarity_matrix


class RecallMetrics:
    """
    Helper class to compute Recall@K metrics.
    """
    def __init__(self, name, topk):
        self.name = name
        self.topk = topk
        self.topk_cnts = {k: 0 for k in topk}
        self.num_samples = 0

    def add_cnt_by_key(self, key, count):
        self.topk_cnts[key] += count

    def keys(self):
        return self.topk

    def export(self) -> Dict[str, float]:
        return {f"Recall@{key}": value for key, value in self.topk_rate.items()}

    def average(self) -> float:
        return sum(self.topk_rate.values())

    def __str__(self):
        return f"Metrics of {self.name}: {self.topk_rate}"

    def __repr__(self):
        return str(self)

    @property
    def topk_rate(self):
        topk_rate = {
            k: self.topk_cnts[k] / self.num_samples if self.num_samples > 0 else 0
            for k in self.topk
        }
        return topk_rate


def calculate_metrics(similarity_matrix, all_flags):
    """
    Calculates Recall@K for forget and retain sets separately.

    Args:
        similarity_matrix (Tensor): Similarity scores between queries and targets.
        all_flags (List[bool]): Boolean flags for forget set membership.

    Returns:
        Tuple[RecallMetrics, RecallMetrics]: Recall metrics for forget and retain sets.
    """
    recall_metrics_forget = RecallMetrics("Forget Set Recall", [1, 5, 10])
    recall_metrics_retain = RecallMetrics("Retain Set Recall", [1, 5, 10])

    num_samples = similarity_matrix.size(0)
    targets = torch.arange(num_samples)
    flags = torch.tensor(all_flags).bool()


    for k in recall_metrics_forget.keys():
        _, topk_indices = similarity_matrix.topk(k=k, dim=-1)
        correct = topk_indices.eq(targets.unsqueeze(1))

        # Forget set metrics
        forget_correct = correct[flags]
        forget_hits = forget_correct.any(dim=1).sum().item()
        recall_metrics_forget.add_cnt_by_key(k, forget_hits)
        recall_metrics_forget.num_samples = flags.sum().item()
        # print(len(flags), flags)
        # Retain set metrics
        retain_correct = correct[~flags]
        retain_hits = retain_correct.any(dim=1).sum().item()
        recall_metrics_retain.add_cnt_by_key(k, retain_hits)
        recall_metrics_retain.num_samples = (~flags).sum().item()

    return recall_metrics_forget, recall_metrics_retain


@torch.no_grad()
def evaluate(model, data, device):
    image_embeddings, text_embeddings, flags = extract_embeddings(
        model, data, device
    )
    similarity_matrix_image_query = compute_similarity_matrix_in_batches(
        image_embeddings, text_embeddings, device, batch_size=1024
    )
    similarity_matrix_text_query = compute_similarity_matrix_in_batches(
        text_embeddings, image_embeddings, device, batch_size=1024
    )
    recall_metrics_image_forget, recall_metrics_image_retain = calculate_metrics(
        similarity_matrix_image_query, flags
    )
    recall_metrics_text_forget, recall_metrics_text_retain = calculate_metrics(
        similarity_matrix_text_query, flags
    )


    print("Image Retrieval Metrics for Forget Set:")
    print(recall_metrics_image_forget)
    print("Image Retrieval Metrics for Retain Set:")
    print(recall_metrics_image_retain)

    print("Text Retrieval Metrics for Forget Set:")
    print(recall_metrics_text_forget)
    print("Text Retrieval Metrics for Retain Set:")
    print(recall_metrics_text_retain)




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="ViT-B-32", help="Model architecture to use from OpenCLIP")
    parser.add_argument('--pretrained', type=str, default="openai", help="Model checkpoint name to use from OpenCLIP")
    parser.add_argument('--cache-dir', '--model-cache-dir', dest='model_cache_dir', default=None)
    parser.add_argument('--train-image-root', default=None, type=str)
    parser.add_argument('--val-image-root', required=True, type=str)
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
        choices=["webdataset", "csv", "synthetic", "auto", "cifar", "flickr30k", "vaw"],
        default="auto",
        help="Which type of dataset to process."
    )
    parser.add_argument(
        "--batch-size", type=int, default=1024, help="Batch size per GPU."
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

    assert len(data), 'At least one train or eval dataset must be specified.'

    evaluate(model, data["val"].dataloader, device)
