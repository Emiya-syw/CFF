import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd
import torch.distributed as dist

from open_clip import create_model_and_transforms, get_tokenizer
from open_clip_train.data import get_data


def init_distributed_mode(args):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ["LOCAL_RANK"])
    else:
        args.rank = -1
        args.world_size = 1
        args.gpu = 0
        return

    torch.cuda.set_device(args.gpu)
    dist.init_process_group(backend="nccl", init_method="env://")
    dist.barrier()


def load_model(args, device):
    model, _, transform = create_model_and_transforms(
        args.model, args.pretrained, device=device, cache_dir=args.model_cache_dir
    )
    model = model.to(device)
    tokenizer = get_tokenizer(args.model, cache_dir=args.model_cache_dir)
    model.eval()
    return model, tokenizer, transform


@torch.no_grad()
def get_features(images, texts, model, device):
    images = images.to(device)
    texts = texts.to(device)
    image_features = F.normalize(model.encode_image(images), dim=-1)
    text_features = F.normalize(model.encode_text(texts), dim=-1)
    return image_features, text_features


@torch.no_grad()
def m_vs_um(f, fm, fum):
    logits_m = f @ fm.T
    logits_um = f @ fum.T
    return logits_m.diag() > logits_um.diag()


@torch.no_grad()
def evaluate(model, dataloader, device, tag, args):
    total = 0
    correct_i2t, correct_t2i, group = 0, 0, 0

    for batch in tqdm(dataloader, disable=args.rank != 0):
        image1, text1, image2, text2 = batch
        f_image1, f_text1 = get_features(image1, text1, model, device)
        f_image2, f_text2 = get_features(image2, text2, model, device)

        bs = f_image1.size(0)
        total += bs

        if "CFR" in tag:
            i2t = m_vs_um(f_image1, f_text2, f_text1) & m_vs_um(f_image2, f_text2, f_text1)
            t2i = m_vs_um(f_text1, f_image2, f_image1) & m_vs_um(f_text2, f_image2, f_image1)
        else:
            i2t = m_vs_um(f_image1, f_text1, f_text2) & m_vs_um(f_image2, f_text2, f_text1)
            t2i = m_vs_um(f_text1, f_image1, f_image2) & m_vs_um(f_text2, f_image2, f_image1)

        correct_i2t += i2t.sum().item()
        correct_t2i += t2i.sum().item()
        group += (i2t & t2i).sum().item()


    if args.distributed:
        tensors = torch.tensor([correct_i2t, correct_t2i, group, total], device=device)
        dist.all_reduce(tensors, op=dist.ReduceOp.SUM)
        correct_i2t, correct_t2i, group, total = tensors.tolist()

    acc_i2t = correct_i2t / total * 100
    acc_t2i = correct_t2i / total * 100
    acc_group = group / total * 100

    if args.rank == 0:
        print(f"{tag}_i2t: {acc_i2t:.2f}% | {tag}_t2i: {acc_t2i:.2f}% | {tag}_group: {acc_group:.2f}%")

    return {f"{tag}_i2t": acc_i2t, f"{tag}_t2i": acc_t2i, f"{tag}_group": acc_group}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ViT-B-32")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--val-data", type=str, default=None)
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--dataset-type", default="vaw")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--distributed", action="store_true", default=False)

    parser.add_argument('--cache-dir', '--model-cache-dir', dest='model_cache_dir', default=None)
    parser.add_argument("--val-image-root", required=True, type=str)
    parser.add_argument("--output-dir", default="results", type=str)
    parser.add_argument("--train-data", type=str, default=None)
    parser.add_argument("--imagenet-val", type=str, default=None)
    parser.add_argument("--imagenet-v2", type=str, default=None)

    args = parser.parse_args()

    if args.distributed:
        init_distributed_mode(args)
        device = torch.device("cuda", args.gpu)
    else:
        args.rank = 0
        args.gpu = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, transform = load_model(args, device)


    if os.path.isdir(args.val_data):
        json_files = ["CFR_obj.json", "CFR_att.json", "CFR_irr.json", "OPR.json", "APR.json", "IPR.json"]
        results = {}
        tem_val_data = args.val_data
        for jf in json_files:
            json_path = os.path.join(tem_val_data, jf)
            if not os.path.exists(json_path):
                if args.rank == 0:
                    print(f"[Warning] {json_path} not found, skip.")
                continue

            args.val_data = json_path
            data = get_data(args, (None, transform), epoch=0, tokenizer=tokenizer)


            # if args.distributed:
            #     sampler = DistributedSampler(data["val"].dataloader.dataset, shuffle=False)
            #     data["val"].dataloader.sampler = sampler

            if args.rank == 0:
                print(f"\n=== Evaluating {jf} ===")

            acc = evaluate(model, data["val"].dataloader, device, tag=jf.replace(".json", ""), args=args)
            results[jf] = acc


        if args.rank == 0:
            flat_dict = {}
            for outer_key, inner_dict in results.items():
                flat_dict.update(inner_dict)

            df = pd.DataFrame([flat_dict])
            name = args.name
            os.makedirs(args.output_dir, exist_ok=True)
            path = os.path.join(args.output_dir, f"{name}_results.csv")
            df.to_csv(path, index=False)
            print(f"\nResults saved to {path}")

    else:
        data = get_data(args, (None, transform), epoch=0, tokenizer=tokenizer)
        evaluate(model, data["val"].dataloader, device, tag="single", args=args)


if __name__ == "__main__":
    main()
