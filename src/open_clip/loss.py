from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    import torch.distributed.nn
    from torch import distributed as dist

    has_distributed = True
except ImportError:
    has_distributed = False

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None
EPSILON = 1e-6


def gather_features(
        image_features,
        text_features,
        local_loss=False,
        gather_with_grad=False,
        rank=0,
        world_size=1,
        use_horovod=False,
        flags = None,
        shift_text_features = None

):
    assert has_distributed, 'torch.distributed did not import correctly, please use a PyTorch version with support.'
    if use_horovod:
        assert hvd is not None, 'Please install horovod'
        if gather_with_grad:
            all_image_features = hvd.allgather(image_features)
            all_text_features = hvd.allgather(text_features)
        else:
            with torch.no_grad():
                all_image_features = hvd.allgather(image_features)
                all_text_features = hvd.allgather(text_features)
            if not local_loss:
                # ensure grads for local rank when all_* features don't have a gradient
                gathered_image_features = list(all_image_features.chunk(world_size, dim=0))
                gathered_text_features = list(all_text_features.chunk(world_size, dim=0))
                gathered_image_features[rank] = image_features
                gathered_text_features[rank] = text_features
                all_image_features = torch.cat(gathered_image_features, dim=0)
                all_text_features = torch.cat(gathered_text_features, dim=0)
    else:
        # We gather tensors from all gpus
        if gather_with_grad:
            all_image_features = torch.cat(torch.distributed.nn.all_gather(image_features), dim=0)
            all_text_features = torch.cat(torch.distributed.nn.all_gather(text_features), dim=0)
            if flags is not None:
                all_flags = torch.cat(torch.distributed.nn.all_gather(flags), dim=0)
                if shift_text_features is not None:
                    all_shift_text_features = torch.cat(torch.distributed.nn.all_gather(shift_text_features), dim=0)
                    return all_image_features, all_text_features, all_shift_text_features, all_flags

                else:
                    return all_image_features, all_text_features, all_flags

        else:
            gathered_image_features = [torch.zeros_like(image_features) for _ in range(world_size)]
            gathered_text_features = [torch.zeros_like(text_features) for _ in range(world_size)]
            dist.all_gather(gathered_image_features, image_features)
            dist.all_gather(gathered_text_features, text_features)
            if not local_loss:
                # ensure grads for local rank when all_* features don't have a gradient
                gathered_image_features[rank] = image_features
                gathered_text_features[rank] = text_features

            all_image_features = torch.cat(gathered_image_features, dim=0)
            all_text_features = torch.cat(gathered_text_features, dim=0)

            if flags is not None:
                gathered_flags = [torch.zeros_like(flags) for _ in range(world_size)]
                dist.all_gather(gathered_flags, flags)
                if not local_loss:
                    gathered_flags[rank] = flags
                all_flags = torch.cat(gathered_flags, dim=0)
                return all_image_features, all_text_features, all_flags


    return all_image_features, all_text_features




class ClipLoss(nn.Module):

    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(
                image_features,
                text_features,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T
                logits_per_text = logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = logit_scale * all_image_features @ all_text_features.T
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            logits_per_text = logit_scale * text_features @ image_features.T

        if logit_bias is not None:
            logits_per_image += logit_bias
            logits_per_text += logit_bias

        return logits_per_image, logits_per_text

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            logit_bias=None,
            output_dict=False,
    ):
        device = image_features.device
        logits_per_image, logits_per_text = self.get_logits(
            image_features,
            text_features,
            logit_scale,
            logit_bias=logit_bias,
        )

        labels = self.get_ground_truth(device, logits_per_image.shape[0])

        total_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        return {"contrastive_loss": total_loss} if output_dict else total_loss

class CoCaLoss(ClipLoss):
    def __init__(
            self,
            caption_loss_weight,
            clip_loss_weight,
            pad_id=0,  # pad_token for open_clip custom tokenizer
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__(
            local_loss=local_loss,
            gather_with_grad=gather_with_grad,
            cache_labels=cache_labels,
            rank=rank,
            world_size=world_size,
            use_horovod=use_horovod
        )

        self.clip_loss_weight = clip_loss_weight
        self.caption_loss_weight = caption_loss_weight
        self.caption_loss = nn.CrossEntropyLoss(ignore_index=pad_id)

    def forward(self, image_features, text_features, logits, labels, logit_scale, output_dict=False):
        if self.clip_loss_weight:
            clip_loss = super().forward(image_features, text_features, logit_scale)
            clip_loss = self.clip_loss_weight * clip_loss
        else:
            clip_loss = torch.tensor(0, device=logits.device)

        caption_loss = self.caption_loss(
            logits.permute(0, 2, 1),
            labels,
        )
        caption_loss = caption_loss * self.caption_loss_weight

        if output_dict:
            return {"contrastive_loss": clip_loss, "caption_loss": caption_loss}

        return clip_loss, caption_loss

class DistillClipLoss(ClipLoss):

    def dist_loss(self, teacher_logits, student_logits):
        return -(teacher_logits.softmax(dim=1) * student_logits.log_softmax(dim=1)).sum(dim=1).mean(dim=0)

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            dist_image_features,
            dist_text_features,
            dist_logit_scale,
            output_dict=False,
    ):
        logits_per_image, logits_per_text = \
            self.get_logits(image_features, text_features, logit_scale)

        dist_logits_per_image, dist_logits_per_text = \
            self.get_logits(dist_image_features, dist_text_features, dist_logit_scale)

        labels = self.get_ground_truth(image_features.device, logits_per_image.shape[0])

        contrastive_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
        ) / 2

        distill_loss = (
            self.dist_loss(dist_logits_per_image, logits_per_image) +
            self.dist_loss(dist_logits_per_text, logits_per_text)
        ) / 2

        if output_dict:
            return {"contrastive_loss": contrastive_loss, "distill_loss": distill_loss}

        return contrastive_loss, distill_loss

class ClipEraseLoss(nn.Module):
    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None, flags=None):
        if self.world_size > 1:
            if flags is not None:
                all_image_features, all_text_features, flags = gather_features(
                    image_features,
                    text_features,
                    flags = flags,
                    local_loss=self.local_loss,
                    gather_with_grad=self.gather_with_grad,
                    rank=self.rank,
                    world_size=self.world_size,
                    use_horovod=self.use_horovod,
                )
            else:
                all_image_features, all_text_features = gather_features(
                    image_features,
                    text_features,
                    local_loss=self.local_loss,
                    gather_with_grad=self.gather_with_grad,
                    rank=self.rank,
                    world_size=self.world_size,
                    use_horovod=self.use_horovod,
                )

            if self.local_loss:
                logits_per_image = logit_scale * image_features @ all_text_features.T
                logits_per_text = logit_scale * text_features @ all_image_features.T
            else:
                logits_per_image = logit_scale * all_image_features @ all_text_features.T
                logits_per_text = logits_per_image.T
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            logits_per_text = logit_scale * text_features @ image_features.T

        if logit_bias is not None:
            logits_per_image += logit_bias
            logits_per_text += logit_bias

        return logits_per_image, logits_per_text, flags

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            dist_image_features,
            dist_text_features,
            dist_logit_scale,
            flags,
            logit_bias=None,
            output_dict=False,
            epoch=0
    ):
        device = image_features.device
        logits_per_image, logits_per_text, forget_set_mask = self.get_logits(
            image_features,
            text_features,
            logit_scale,
            logit_bias=logit_bias,
            flags=flags
        )
        dist_logits_per_image, dist_logits_per_text, _ = \
            self.get_logits(dist_image_features, dist_text_features, dist_logit_scale)

        labels = self.get_ground_truth(device, logits_per_image.shape[0])

        retain_set_mask = ~forget_set_mask

        results = {}

        ### FM
        # forget_set_image_loss = (
        #     forget_set_mask * (-F.log_softmax(logits_per_image,dim=-1)[:,forget_set_mask]).mean(dim=-1)
        # ).mean()
        # forget_set_text_loss = (
        #     forget_set_mask * (-F.log_softmax(logits_per_text,dim=-1)[:,forget_set_mask]).mean(dim=-1)
        # ).mean()
        # print(forget_set_mask.shape, logits_per_image.shape, labels.shape)
        forget_set_image_loss = (
            forget_set_mask * F.cross_entropy(logits_per_image, labels, reduction="none")
        ).mean()
        forget_set_text_loss = (
            forget_set_mask * F.cross_entropy(logits_per_text, labels, reduction="none")
        ).mean()
        loss_fm = - forget_set_image_loss - forget_set_text_loss
        results["FM"] = 3*loss_fm
        ### RM
        retain_set_image_loss = (
            retain_set_mask * F.cross_entropy(logits_per_image, labels, reduction="none")
        ).mean()
        retain_set_text_loss = (
            retain_set_mask * F.cross_entropy(logits_per_text, labels, reduction="none")
        ).mean()
        loss_rm = retain_set_image_loss + retain_set_text_loss
        results["RM"] = loss_rm
        ### KL
        probs_per_image = F.softmax(logits_per_image, dim=-1)
        probs_per_text = F.softmax(logits_per_text, dim=-1)
        probs_per_image_from_model_ori = F.softmax(
            dist_logits_per_image, dim=-1
        )
        probs_per_text_from_model_ori = F.softmax(
            dist_logits_per_text, dim=-1
        )

        kl_div_image_loss = (
            retain_set_mask.unsqueeze(1)
            * F.kl_div(
                torch.log(probs_per_image + EPSILON),
                probs_per_image_from_model_ori,
                reduction="none",
            )
        ).mean()
        kl_div_text_loss = (
            retain_set_mask.unsqueeze(1)
            * F.kl_div(
                torch.log(probs_per_text + EPSILON),
                probs_per_text_from_model_ori,
                reduction="none",
            )
        ).mean()
        loss_kl = kl_div_image_loss + kl_div_text_loss
        results["KL"] = 3*loss_kl

        return results if output_dict else loss_fm+loss_rm+loss_kl

def skew(A):
    return A - A.T

def orthogonal_matrix(A):
    return torch.matrix_exp(skew(A))

class LearnableOrthogonal(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(r, r))

    def forward(self):
        return orthogonal_matrix(self.A)          # [r, r]

class SVDLinearDecomposer(nn.Module):
    def __init__(self, W_obj_init, W_att_init, obj_proto, att_proto, all_proto, use_residual=False):
        """
        W_init: [D, r]
        """
        super().__init__()

        D, r_obj = W_obj_init.shape
        D, r_att = W_att_init.shape
        self.use_residual = use_residual

        # --- Frozen initial bases ---
        self.register_buffer("W_obj_init", W_obj_init.clone())
        self.register_buffer("W_att_init", W_att_init.clone())

        # --- Learnable orthogonal rotation ---
        self.R_obj = LearnableOrthogonal(r_obj)
        self.R_att = LearnableOrthogonal(r_att)

        self.obj_proto = obj_proto
        self.att_proto = att_proto
        self.all_proto = all_proto

        # --- Optional residual ---
        if use_residual:
            self.delta_obj = nn.Linear(D, r_obj, bias=False)
            self.delta_att = nn.Linear(D, r_att, bias=False)
            nn.init.zeros_(self.delta_obj.weight)
            nn.init.zeros_(self.delta_att.weight)

    def select_attribute_components(self, W_ica, attr_proto, all_proto, top_k=1):
        # W_ica_norm: [D, r]
        W_ica_norm = F.normalize(W_ica, dim=0, eps=1e-6)


        # pn: [D]
        attr_proto = attr_proto.view(-1)
        if all_proto is not None:
            all_proto = all_proto.view(-1)
            attr_proto = attr_proto - all_proto
        pn = F.normalize(attr_proto, dim=0, eps=1e-6)


        # sims: [r]
        sims = torch.matmul(pn, W_ica_norm)            # (1,D) @ (D,r) = (r)


        scores = sims                                   # [r]
        # print(scores)

        topk_idx = torch.topk(scores, k=top_k).indices  # [k]


        W_att_init = W_ica[:, topk_idx]                # [D, k]

        return W_att_init

    def forward(self, h, obj_topk=None, att_topk=None):

        W_obj = self.W_obj_init @ self.R_obj()    # [D, r]
        W_att = self.W_att_init @ self.R_att()


        if self.use_residual:
            W_obj = W_obj + self.delta_obj.weight.T
            W_att = W_att + self.delta_att.weight.T

        if obj_topk is not None:
            W_obj = self.select_attribute_components(W_obj, self.obj_proto, self.all_proto, obj_topk)
        if att_topk is not None:
            W_att = self.select_attribute_components(W_att, self.att_proto, self.all_proto, att_topk)


        z_obj = h @ W_obj      # [B, r]
        z_att = h @ W_att


        h_obj = z_obj @ W_obj.T
        h_att = z_att @ W_att.T

        h_rest = h - h_obj - h_att
        return h_obj, h_att, h_rest, z_obj, z_att

class ClipAITFLoss(nn.Module):
    def __init__(
            self,
            local_loss=False,
            gather_with_grad=False,
            cache_labels=False,
            rank=0,
            world_size=1,
            use_horovod=False,
            lambda_pos=1.0,
            lambda_atom=0.5,
            lambda_base=1.0,
            k=3,
            r=16,
            flipepoch=1,
    ):
        super().__init__()
        self.local_loss = local_loss
        self.gather_with_grad = gather_with_grad
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.use_horovod = use_horovod
        self.similarity = nn.CosineSimilarity(dim=1, eps=1e-6)
        # cache state
        self.prev_num_logits = 0
        self.labels = {}
        self.lambda_pos = lambda_pos
        self.lambda_base = lambda_base
        self.lambda_atom = lambda_atom
        self.prototype_max_items = 512
        if k < 1:
            raise ValueError("k must be at least 1")
        self.topk = k
        self.r = r
        self.flip_epoch = flipepoch
        self.obj_img_buffer = []
        self.obj_txt_buffer = []
        self.att_img_buffer = []
        self.att_txt_buffer = []
        self.all_img_buffer = []
        self.all_txt_buffer = []

    def select_r_from_pca(
        self,
        U_full: torch.Tensor,
        prototype: torch.Tensor,
        eta: float = 0.8,
    ):
        p = F.normalize(prototype.squeeze(0), dim=0)
        U = F.normalize(U_full, dim=0)
        proj_energy = torch.matmul(U.T, p) ** 2
        total_energy = torch.sum(proj_energy) + 1e-12
        cum_energy = torch.cumsum(proj_energy.cpu(), dim=0).to(proj_energy.device)
        recon_ratio = cum_energy / total_energy
        r_star = int((recon_ratio >= eta).nonzero(as_tuple=True)[0][0].item()) + 1
        A = F.normalize(U_full[:, :r_star], dim=0)
        return r_star, A

    def init_svd_decomposer(self, device):
        self.img_obj_proto = self.get_prototype(self.obj_img_buffer, device)
        self.img_att_proto = self.get_prototype(self.att_img_buffer, device)
        self.txt_obj_proto = self.get_prototype(self.obj_txt_buffer, device)
        self.txt_att_proto = self.get_prototype(self.att_txt_buffer, device)

        self.img_proto = self.get_prototype(self.all_img_buffer,device)
        self.txt_proto = self.get_prototype(self.all_txt_buffer,device)

        A_img_obj = self.compute_atomic_subspace(self.att_img_buffer, rank=self.r, device=device)
        A_txt_obj = self.compute_atomic_subspace(self.att_txt_buffer, rank=self.r, device=device)
        A_img_att = self.compute_atomic_subspace(self.obj_img_buffer, rank=self.r, device=device)
        A_txt_att = self.compute_atomic_subspace(self.obj_txt_buffer, rank=self.r, device=device)

        self.r_img_obj, A_img_obj = self.select_r_from_pca(A_img_obj, self.img_obj_proto)
        self.r_txt_obj, A_txt_obj = self.select_r_from_pca(A_txt_obj, self.txt_obj_proto)
        self.r_img_att, A_img_att = self.select_r_from_pca(A_img_att, self.img_att_proto)
        self.r_txt_att, A_txt_att = self.select_r_from_pca(A_txt_att, self.txt_att_proto)

        self.k_img_obj = min(self.topk, self.r_img_obj)
        self.k_txt_obj = min(self.topk, self.r_txt_obj)
        self.k_img_att = min(self.topk, self.r_img_att)
        self.k_txt_att = min(self.topk, self.r_txt_att)

        self.decomposer_img = SVDLinearDecomposer(A_img_obj, A_img_att, obj_proto=self.img_obj_proto, att_proto=self.img_att_proto, all_proto=self.img_proto)
        self.decomposer_txt = SVDLinearDecomposer(A_txt_obj, A_txt_att, obj_proto=self.txt_obj_proto, att_proto=self.txt_att_proto, all_proto=self.txt_proto)


    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1 and self.local_loss:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def update_prototype_buffer(self, feats, buffer):
        """feats: [N, D], buffer: list of tensors"""

        if feats is None:
            return
        feats = feats.detach().cpu()

        for i in range(feats.shape[0]):
            buffer.append(feats[i])


        if len(buffer) > self.prototype_max_items:
            buffer[:] = buffer[-self.prototype_max_items:]

    def get_prototype(self, buffer, device):
        if isinstance(buffer, list):
            if len(buffer) == 0:

                return None

            proto = torch.stack(buffer, dim=0).mean(dim=0, keepdim=True)
        else:
            proto = buffer.mean(dim=0, keepdim=True)

        return proto.to(device)

    def compute_atomic_subspace(self, buffer, rank, device):
        if isinstance(buffer, list):
            if not buffer:
                raise ValueError("AITF prototype buffers contain no forget samples")
            X = torch.stack(buffer, dim=0).to(device)  # [N, D]
        else:
            X = buffer.to(device)
        X = X - X.mean(dim=0, keepdim=True)
        if rank is None:
            rank = X.shape[1]


        if dist.is_available() and dist.is_initialized():
            if dist.get_rank() == 0:
                _, _, V = torch.pca_lowrank(X, q=rank)
                A = V[:, :rank].contiguous()
            else:
                A = torch.empty(X.shape[1], rank, device=device, dtype=X.dtype)
            dist.broadcast(A, src=0)
        else:
            _, _, V = torch.pca_lowrank(X, q=rank)
            A = V[:, :rank]
        return A


    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            dist_image_features,
            dist_text_features,
            flags,
            epoch,
            logit_bias=None,
            output_dict=False,
    ):
        results = {}
        n_forget = torch.sum(flags).clamp_min(1)
        device = image_features.device
        if image_features.shape[0] % 3:
            raise ValueError("AITF batches must contain three equally sized feature groups")
        each_num = image_features.shape[0] // 3
        types = torch.tensor(
            [1] * each_num + [2] * each_num + [3] * each_num,
            device=image_features.device,
        )
        base_image_features = image_features[types==1]
        same_obj_image_features = image_features[types==2]
        same_att_image_features = image_features[types==3]
        base_text_features = text_features[types==1]
        same_obj_text_features = text_features[types==2]
        same_att_text_features = text_features[types==3]

        # print(new_base_image_features.shape)

        base_dist_image_features =  dist_image_features[types==1]
        same_dist_obj_image_features = dist_image_features[types==2]
        same_dist_att_image_features = dist_image_features[types==3]
        base_dist_text_features =  dist_text_features[types==1]
        same_dist_obj_text_features = dist_text_features[types==2]
        same_dist_att_text_features = dist_text_features[types==3]

        if self.world_size > 1:
            all_same_obj_image_features, all_same_obj_text_features, forget_set_mask = gather_features(
                same_obj_image_features,
                same_obj_text_features,
                flags=flags,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )
            all_same_att_image_features, all_same_att_text_features, forget_set_mask = gather_features(
                same_att_image_features,
                same_att_text_features,
                flags=flags,
                local_loss=self.local_loss,
                gather_with_grad=self.gather_with_grad,
                rank=self.rank,
                world_size=self.world_size,
                use_horovod=self.use_horovod,
            )
            new_base_image_features = torch.cat(
                [all_same_obj_image_features, all_same_att_image_features[forget_set_mask]], dim=0
            )
            new_base_text_features = torch.cat(
                [all_same_obj_text_features, all_same_att_text_features[forget_set_mask]], dim=0
            )
            logits_per_image = logit_scale * new_base_image_features @ new_base_text_features.T
            logits_per_text = logits_per_image.T
        else:
            new_base_image_features = torch.cat([same_obj_image_features,same_att_image_features[flags]],dim=0)
            new_base_text_features = torch.cat([same_obj_text_features,same_att_text_features[flags]],dim=0)
            logits_per_image = logit_scale * new_base_image_features @ new_base_text_features.T
            logits_per_text = logit_scale * new_base_text_features @ new_base_image_features.T
        if logit_bias is not None:
            logits_per_image += logit_bias
            logits_per_text += logit_bias

        labels = self.get_ground_truth(device, logits_per_image.shape[0])
        self.decomposer_img.to(device)
        self.decomposer_txt.to(device)



        if epoch < self.flip_epoch:
            ### decomposer


            ### ---------- IMG DECOMPOSER ----------
            _, _, _, base_img_obj_proj, base_img_att_proj = self.decomposer_img(base_dist_image_features.detach(), self.k_img_obj, self.k_img_att)
            _, _, _, same_obj_obj_proj, _ = self.decomposer_img(same_dist_obj_image_features.detach(), self.k_img_obj, self.k_img_att)
            _, _, _, _, same_att_att_proj = self.decomposer_img(same_dist_att_image_features.detach(), self.k_img_obj, self.k_img_att)



            L_img_obj_consist = ((base_img_obj_proj - same_obj_obj_proj).pow(2).sum(-1) * flags).sum() /n_forget
            L_img_att_consist = ((base_img_att_proj - same_att_att_proj).pow(2).sum(-1) * flags).sum() /n_forget


            ### ---------- TXT DECOMPOSER ----------
            _, _, _, base_txt_obj_proj, base_txt_att_proj = self.decomposer_txt(base_dist_text_features.detach(), self.k_txt_obj, self.k_txt_att)
            _, _, _, same_txt_obj_obj_proj, _ = self.decomposer_txt(same_dist_obj_text_features.detach(), self.k_txt_obj, self.k_txt_att)
            _, _, _, _, same_txt_att_att_proj = self.decomposer_txt(same_dist_att_text_features.detach(), self.k_txt_obj, self.k_txt_att)


            ## 1) Consistency
            L_txt_obj_consist = ((base_txt_obj_proj - same_txt_obj_obj_proj).pow(2).sum(-1) * flags).sum() /n_forget
            L_txt_att_consist = ((base_txt_att_proj - same_txt_att_att_proj).pow(2).sum(-1) * flags).sum() /n_forget


            results["decomposer"] = self.lambda_atom * (
                L_img_obj_consist + L_img_att_consist +
                L_txt_obj_consist + L_txt_att_consist
            )

        elif epoch >= self.flip_epoch:
            if epoch == self.flip_epoch:
                for p in self.decomposer_img.parameters():
                    p.requires_grad = False
                for p in self.decomposer_txt.parameters():
                    p.requires_grad = False

            _, _, dynamic_base_img_rest, _, _ = self.decomposer_img(base_image_features, self.k_img_obj, self.k_img_att)
            _, _, dynamic_base_txt_rest, _, _ = self.decomposer_txt(base_text_features, self.k_txt_obj, self.k_txt_att)
            sim_forget = self.similarity(dynamic_base_img_rest, dynamic_base_txt_rest)
            loss_forget_res = (flags * sim_forget).sum() / n_forget
            results["forget"] = self.lambda_pos*loss_forget_res

            loss = (
                (F.cross_entropy(logits_per_image, labels, reduction="none")).mean() +
                (F.cross_entropy(logits_per_text, labels, reduction="none")).mean()
            ) / 2
            results["base"] = self.lambda_base*loss


        return results if output_dict else None


def neighbour_exchange(from_rank, to_rank, tensor, group=None):
    tensor_recv = torch.zeros_like(tensor)
    send_op = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor,
        to_rank,
        group=group,
    )
    recv_op = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_recv,
        from_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op, recv_op])
    for req in reqs:
        req.wait()
    return tensor_recv


def neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    tensor_from_left = torch.zeros_like(tensor_to_right)
    tensor_from_right = torch.zeros_like(tensor_to_left)
    send_op_left = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_left,
        left_rank,
        group=group,
    )
    send_op_right = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_right,
        right_rank,
        group=group,
    )
    recv_op_left = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_left,
        left_rank,
        group=group,
    )
    recv_op_right = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_right,
        right_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op_right, send_op_left, recv_op_right, recv_op_left])
    for req in reqs:
        req.wait()
    return tensor_from_right, tensor_from_left


class NeighbourExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, from_rank, to_rank, group, tensor):
        ctx.group = group
        ctx.from_rank = from_rank
        ctx.to_rank = to_rank
        return neighbour_exchange(from_rank, to_rank, tensor, group=group)

    @staticmethod
    def backward(ctx, grad_output):
        return (None, None, None) + (NeighbourExchange.apply(ctx.to_rank, ctx.from_rank, ctx.group, grad_output),)


def neighbour_exchange_with_grad(from_rank, to_rank, tensor, group=None):
    return NeighbourExchange.apply(from_rank, to_rank, group, tensor)


class NeighbourExchangeBidir(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left_rank, right_rank, group, tensor_to_left, tensor_to_right):
        ctx.group = group
        ctx.left_rank = left_rank
        ctx.right_rank = right_rank
        return neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=group)

    @staticmethod
    def backward(ctx, *grad_outputs):
        return (None, None, None) + \
            NeighbourExchangeBidir.apply(ctx.right_rank, ctx.left_rank, ctx.group, *grad_outputs)


def neighbour_exchange_bidir_with_grad(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    return NeighbourExchangeBidir.apply(left_rank, right_rank, group, tensor_to_left, tensor_to_right)


class SigLipLoss(nn.Module):
    """ Sigmoid Loss for Language Image Pre-Training (SigLIP) - https://arxiv.org/abs/2303.15343

    @article{zhai2023sigmoid,
      title={Sigmoid loss for language image pre-training},
      author={Zhai, Xiaohua and Mustafa, Basil and Kolesnikov, Alexander and Beyer, Lucas},
      journal={arXiv preprint arXiv:2303.15343},
      year={2023}
    }
    """
    def __init__(
            self,
            cache_labels: bool = False,
            rank: int = 0,
            world_size: int = 1,
            dist_impl: Optional[str] = None,
    ):
        super().__init__()
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.dist_impl = dist_impl or 'bidir'  # default to bidir exchange for now, this will likely change
        assert self.dist_impl in ('bidir', 'shift', 'reduce', 'gather')

        # cache state FIXME cache not currently used, worthwhile?
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, dtype, num_logits, negative_only=False) -> torch.Tensor:
        labels = -torch.ones((num_logits, num_logits), device=device, dtype=dtype)
        if not negative_only:
            labels = 2 * torch.eye(num_logits, device=device, dtype=dtype) + labels
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        logits = logit_scale * image_features @ text_features.T
        if logit_bias is not None:
            logits += logit_bias
        return logits

    def _loss(self, image_features, text_features, logit_scale, logit_bias=None, negative_only=False):
        logits = self.get_logits(image_features, text_features, logit_scale, logit_bias)
        labels = self.get_ground_truth(
            image_features.device,
            image_features.dtype,
            image_features.shape[0],
            negative_only=negative_only,
        )
        loss = -F.logsigmoid(labels * logits).sum() / image_features.shape[0]
        return loss

    def forward(self, image_features, text_features, logit_scale, logit_bias, output_dict=False):
        loss = self._loss(image_features, text_features, logit_scale, logit_bias)

        if self.world_size > 1:
            if self.dist_impl == 'bidir':
                right_rank = (self.rank + 1) % self.world_size
                left_rank = (self.rank - 1 + self.world_size) % self.world_size
                text_features_to_right = text_features_to_left = text_features
                num_bidir, remainder = divmod(self.world_size - 1, 2)
                for i in range(num_bidir):
                    text_features_recv = neighbour_exchange_bidir_with_grad(
                        left_rank,
                        right_rank,
                        text_features_to_left,
                        text_features_to_right,
                    )
                    for f in text_features_recv:
                        loss += self._loss(
                            image_features,
                            f,
                            logit_scale,
                            logit_bias,
                            negative_only=True,
                        )
                    text_features_to_left, text_features_to_right = text_features_recv

                if remainder:
                    text_features_recv = neighbour_exchange_with_grad(
                        left_rank,
                        right_rank,
                        text_features_to_right
                    )
                    loss += self._loss(
                        image_features,
                        text_features_recv,
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
            elif self.dist_impl == "shift":
                right_rank = (self.rank + 1) % self.world_size
                left_rank = (self.rank - 1 + self.world_size) % self.world_size
                text_features_to_right = text_features
                for i in range(self.world_size - 1):
                    text_features_from_left = neighbour_exchange_with_grad(
                        left_rank,
                        right_rank,
                        text_features_to_right,
                    )
                    loss += self._loss(
                        image_features,
                        text_features_from_left,
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
                    text_features_to_right = text_features_from_left
            elif self.dist_impl == "reduce":
                for i in range(self.world_size):
                    text_from_other = torch.distributed.nn.all_reduce(
                        text_features * (self.rank == i),
                        torch.distributed.ReduceOp.SUM,
                    )
                    loss += float(i != self.rank) * self._loss(
                        image_features,
                        text_from_other,
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
            elif self.dist_impl == "gather":
                all_text = torch.distributed.nn.all_gather(text_features)
                for i in range(self.world_size):
                    loss += float(i != self.rank) * self._loss(
                        image_features,
                        all_text[i],
                        logit_scale,
                        logit_bias,
                        negative_only=True,
                    )
            else:
                assert False

        return {"contrastive_loss": loss} if output_dict else loss
