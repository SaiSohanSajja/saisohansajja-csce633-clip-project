"""
    implementation of other two-way contrastive losses
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


# https://github.com/Spijkervet/SimCLR/blob/master/simclr/modules/gather.py
class GatherLayer(torch.autograd.Function):
    """Gather tensors from all process, supporting backward propagation."""

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = [torch.zeros_like(input) for _ in range(dist.get_world_size())]
        dist.all_gather(output, input)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        (input,) = ctx.saved_tensors
        grad_out = torch.zeros_like(input)
        grad_out[:] = grads[dist.get_rank()]
        return grad_out


class CLIP_Loss(nn.Module):

    def __init__(self, world_size=8, temperature=0.01, personalized_tau=False, image_tau=None, text_tau=None):
        super(CLIP_Loss, self).__init__()
        self.world_size = world_size
        self.temperature = temperature
        self.personalized_tau = personalized_tau # if true, then temperatures are learnable
        self.image_tau = image_tau
        self.text_tau = text_tau

    def forward(self, image_features, text_features, image_idx=None, text_idx=None):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        if self.personalized_tau:
            image_temp = self.image_tau[image_idx]
            text_temp = self.text_tau[text_idx]
            sim = torch.einsum('i d, j d -> i j', text_features, image_features)
            labels = torch.arange(image_features.shape[0], device=image_features.device)
            total_loss = (F.cross_entropy(sim / text_temp, labels) + F.cross_entropy(sim.t() / image_temp, labels)) / 2

        else:
            sim = torch.einsum('i d, j d -> i j', text_features, image_features) / self.temperature
            labels = torch.arange(image_features.shape[0], device=image_features.device)
            total_loss = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)) / 2

        return total_loss



class SogCLR_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.1, temperature=0.07, world_size=8, bsz=128, enable_surrogate=False, surrogate_c=1.0,
                lamda_rho=1.0, lamda_init=1.0):
        
        #Inputs:
        #   N is number of samples in training set
        
        super(SogCLR_Loss, self).__init__()
        self.world_size = world_size
        self.s_I = torch.zeros(N).cuda()
        self.s_T = torch.zeros(N).cuda()
        self.b_I = torch.zeros(N).cuda()
        self.b_T = torch.zeros(N).cuda()
        self.gamma = gamma
        self.temperature = temperature
        self.eps = 1e-8
        self.bsz = bsz
        self.mask_neg = (1.0 - torch.eye(bsz)).cuda()
        self.enable_surrogate = enable_surrogate
        self.c = surrogate_c # margin parameter for the square hinge loss

    def _sqh(self, x):
        return torch.max(torch.zeros_like(x), x + self.c) ** 2

    def forward(self, image_features, text_features, image_ids, text_ids, epoch):
        
        #Inputs:
        #    image_features, text_features is l2-normalized tensor
        #    image_features, text_features: [batch_size, emb_dim]
        
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        # E_I(x_i)*E_T(t) - E_I(x_i)*E_T(t_i)
        image_diffs = sim - diag_sim[:, None]
        # E_I(x)*E_T(t_i) - E_I(x_i)*E_T(t_i)
        text_diffs = sim - diag_sim[None, :]

        if self.enable_surrogate:
            image_diffs = self._sqh(image_diffs)
            text_diffs = self._sqh(text_diffs)

        image_diffs_d_temps = (image_diffs / self.temperature).clone().detach_()
        text_diffs_d_temps = (text_diffs / self.temperature).clone().detach_()
        
        # update b
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]
        
        exp_image_diffs = torch.exp(image_diffs_d_temps - self.b_I[image_ids][:, None]) * self.mask_neg # -b to avoid exp operation overflow
        exp_text_diffs = torch.exp(text_diffs_d_temps - self.b_T[text_ids][None, :]) * self.mask_neg

        g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True) / (batch_size-1)
        g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True) / (batch_size-1)

        # print("g_I:", g_I.mean())
        # print("g_T:", g_T.mean())

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()
        
        weights_image = exp_image_diffs / (s_I + self.eps)
        weights_text = exp_text_diffs / (s_T + self.eps)

        if torch.any(torch.isnan(weights_image)):
            assert 0, "weights_image has nan."
        if torch.any(torch.isnan(weights_text)):
            assert 0, "weights_text has nan."

        image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True) / (batch_size-1)
        text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True) / (batch_size-1)

        total_loss = image_loss.mean() + text_loss.mean()

        return total_loss, 0.0, 0.0



class SogCLR_FN_Loss(nn.Module):
    """
    SogCLR with false-negative-aware negative weighting (our novelty).

    Idea: web captions are noisy, so a batch often holds a "negative" that actually matches
    the anchor. For image anchor i, the negative caption t_j is flagged as a likely false
    negative if it is very similar to i's own caption t_i (text-text cosine >= fn_threshold).
    For text anchor j, the negative image x_i is flagged if x_i is very similar to x_j
    (image-image cosine). Flagged negatives get weight fn_alpha (0 = drop, 0.5 = half weight).

    Key difference from simply masking the loss: the weights are applied inside SogCLR's
    moving-average estimate s as well, so likely false negatives do not inflate the running
    denominator that every later step reuses.

    Flagging starts at fn_start_epoch, because early embeddings are not yet meaningful.
    Safety cap: each anchor flags at most fn_topk negatives (its most similar ones), so a
    collapsed embedding space can never mask out every negative (fn_topk <= 0 disables the cap).
    With fn_threshold > 1 (cosine never exceeds 1) this reduces exactly to SogCLR_Loss.
    """
    def __init__(self, N=2900000, gamma=0.8, temperature=0.01, world_size=1, bsz=128,
                 fn_threshold=0.9, fn_alpha=0.0, fn_start_epoch=5, fn_topk=2, device=None,
                 tau_consistent=False):
        super(SogCLR_FN_Loss, self).__init__()
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.world_size = world_size
        self.s_I = torch.zeros(N, device=device)
        self.s_T = torch.zeros(N, device=device)
        self.b_I = torch.zeros(N, device=device)
        self.b_T = torch.zeros(N, device=device)
        self.gamma = gamma
        self.temperature = temperature
        self.eps = 1e-8
        self.mask_neg = (1.0 - torch.eye(bsz)).to(device)
        self.fn_threshold = fn_threshold
        self.fn_alpha = fn_alpha
        self.fn_start_epoch = fn_start_epoch
        self.fn_topk = fn_topk
        self.last_fn_frac = 0.0  # fraction of negatives flagged in the last batch (for logging)
        self.last_wmean = 0.0    # mean weight on a negative in the last batch (1 = healthy scale)
        # tau-consistent state (novelty 3): instead of s and a monotone running max b, both in units of
        # 1/tau, store L = log(s) + b = log of the averaged exp(diff / tau_old) plus the tau_old it was
        # measured at. When tau changes, L is converted to the new tau, so the memory never goes stale.
        self.tau_consistent = tau_consistent
        if tau_consistent:
            self.L_I = torch.zeros(N, device=device)
            self.L_T = torch.zeros(N, device=device)
            self.tau_I = torch.full((N,), float(temperature), device=device)
            self.tau_T = torch.full((N,), float(temperature), device=device)

    def _flag(self, intra_sim, mask_neg, dim):
        """Flag negatives whose intra-modal similarity >= threshold, keeping at most fn_topk per anchor.
        dim=1: anchors are rows. dim=0: anchors are columns."""
        flags = (intra_sim >= self.fn_threshold) & mask_neg.bool()
        k = min(self.fn_topk, intra_sim.shape[0] - 1)
        if k > 0:
            scores = intra_sim.masked_fill(~mask_neg.bool(), float('-inf'))
            top = torch.zeros_like(flags)
            top.scatter_(dim, scores.topk(k, dim=dim).indices, True)
            flags = flags & top
        return flags

    def forward(self, image_features, text_features, image_ids, text_ids, epoch):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # work in float32 even under AMP: sim / 0.01 goes up to 100 before exp
        image_features = image_features.float()
        text_features = text_features.float()

        sim = image_features @ text_features.t()      # sim[i, j] = <x_i, t_j>
        diag_sim = torch.diagonal(sim)
        batch_size = sim.shape[0]
        mask_neg = self.mask_neg[:batch_size, :batch_size]

        image_diffs = sim - diag_sim[:, None]         # row i: image anchor i vs captions j
        text_diffs = sim - diag_sim[None, :]          # col j: caption anchor j vs images i

        # ---- false-negative weights (no gradient flows through the mask) ----
        with torch.no_grad():
            m_I = mask_neg.clone()   # weights for image anchors, indexed [i, j]
            m_T = mask_neg.clone()   # weights for text anchors, indexed [i, j] (column = anchor)
            self.last_fn_frac = 0.0
            if epoch >= self.fn_start_epoch and self.fn_threshold <= 1.0:
                tt = text_features @ text_features.t()    # caption-caption similarity
                ii = image_features @ image_features.t()  # image-image similarity
                fn_I = self._flag(tt, mask_neg, dim=1)   # image anchor i = row
                fn_T = self._flag(ii, mask_neg, dim=0)   # text anchor j = column
                m_I[fn_I] = self.fn_alpha
                m_T[fn_T] = self.fn_alpha
                self.last_fn_frac = (fn_I.sum() + fn_T.sum()).item() / (2.0 * batch_size * (batch_size - 1))
            n_I = m_I.sum(dim=1, keepdim=True).clamp(min=1.0)   # effective number of negatives
            n_T = m_T.sum(dim=0, keepdim=True).clamp(min=1.0)

        image_diffs_d_temps = (image_diffs / self.temperature).detach()
        text_diffs_d_temps = (text_diffs / self.temperature).detach()

        if self.tau_consistent:
            exp_image_diffs, s_I, g_I = self._tc_update(image_diffs_d_temps, m_I, n_I, image_ids, epoch, 1)
            exp_text_diffs, s_T, g_T = self._tc_update(text_diffs_d_temps, m_T, n_T, text_ids, epoch, 0)
        else:
            # running max b, only to keep exp() from overflowing (same as SogCLR)
            old_b_I = self.b_I[image_ids]
            new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
            self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

            old_b_T = self.b_T[text_ids]
            new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
            self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

            exp_image_diffs = torch.exp(image_diffs_d_temps - self.b_I[image_ids][:, None]) * m_I
            exp_text_diffs = torch.exp(text_diffs_d_temps - self.b_T[text_ids][None, :]) * m_T

            # batch estimate g, averaged over the *effective* negatives
            g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True) / n_I
            g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True) / n_T

            # moving average s = (1 - gamma) * s_old + gamma * g  (rescaled when b changes)
            if epoch == 0:
                s_I = g_I
                s_T = g_T
            else:
                s_I = (1.0 - self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
                s_T = (1.0 - self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
                s_I = s_I.reshape(g_I.shape)
                s_T = s_T.reshape(g_T.shape)

            self.s_I[image_ids] = s_I.squeeze()
            self.s_T[text_ids] = s_T.squeeze()

        weights_image = exp_image_diffs / (s_I + self.eps)
        weights_text = exp_text_diffs / (s_T + self.eps)
        with torch.no_grad():
            self.last_wmean = 0.5 * ((weights_image.sum() / m_I.sum()) + (weights_text.sum() / m_T.sum())).item()

        if torch.any(torch.isnan(weights_image)) or torch.any(torch.isnan(weights_text)):
            assert 0, "SogCLR_FN weights have nan."

        image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True) / n_I
        text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True) / n_T

        total_loss = image_loss.mean() + text_loss.mean()

        return total_loss, 0.0, 0.0

    @torch.no_grad()
    def _tc_update(self, d_t, m, n_eff, ids, epoch, dim):
        """tau-consistent moving average. d_t = diffs / tau (detached), anchors along `dim`.
        Converts the stored log-estimate L from the tau it was measured at to the current tau with
        log-sum-exp temperature scaling: (L + log n) * tau_old / tau_new - log n, exact when one negative
        dominates the sum (the usual case at tau ~ 0.01). With constant tau it equals SogCLR exactly."""
        L_store = self.L_I if dim == 1 else self.L_T
        tau_store = self.tau_I if dim == 1 else self.tau_T
        log_n = torch.log(n_eff.squeeze().clamp(min=1.0))
        L_old = (L_store[ids] + log_n) * (tau_store[ids] / self.temperature) - log_n
        row_max = d_t.masked_fill(m <= 0, float('-inf')).amax(dim=dim)
        row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        b = torch.maximum(row_max, L_old) if epoch > 0 else row_max      # per-step max: never stale
        b_b = b[:, None] if dim == 1 else b[None, :]
        exp_d = torch.exp(d_t - b_b) * m
        g = exp_d.sum(dim=dim, keepdim=True) / n_eff
        if epoch == 0:
            s = g
        else:
            s_old = torch.exp(L_old - b)
            s = ((1.0 - self.gamma) * s_old + self.gamma * g.squeeze()).reshape(g.shape)
        L_store[ids] = torch.log(s.squeeze() + 1e-30) + b
        tau_store[ids] = self.temperature
        return exp_d, s, g



# add some new features to iSogCLR
class iSogCLR_New_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.8, tau_init=0.01, world_size=8, bsz=128, rho_I=8.0, rho_T=8.0,
                       use_temp_net=True, feature_dim=256):  # use temperature network      
        
        #Inputs:
        #   N is number of samples in training set
        
        super(iSogCLR_New_Loss, self).__init__()
        self.world_size = world_size
        self.s_I = torch.zeros(N).cuda()
        self.s_T = torch.zeros(N).cuda()
        self.b_I = torch.zeros(N).cuda()
        self.b_T = torch.zeros(N).cuda()
        self.gamma = gamma
        self.eps = 1e-14
        self.bsz = bsz
        self.mask_neg = (1.0 - torch.eye(bsz)).cuda()

        self.tau_min, self.tau_max = 0.005, 0.05

        self.rho_I = rho_I
        self.rho_T = rho_T

        self.use_temp_net = use_temp_net

        self.eta_init = 1e-5  

        if self.use_temp_net:
            self.image_temp_gen = TempGenerator(feature_dim=feature_dim, M=256, tau_min=self.tau_min, tau_max=self.tau_max).cuda()
            self.text_temp_gen = TempGenerator(feature_dim=feature_dim, M=256, tau_min=self.tau_min, tau_max=self.tau_max).cuda()
        else:
            self.beta_u = 0.5
            self.grad_clip = 5.0
            self.tau_I = torch.ones(N).cuda() * tau_init
            self.tau_T = torch.ones(N).cuda() * tau_init
            self.u_I = torch.zeros(N).cuda()
            self.u_T = torch.zeros(N).cuda()


    def forward(self, image_features, text_features, image_ids, text_ids, epoch, max_epoch):
        
        #Inputs:
        #    image_features, text_features is l2-normalized tensor
        #    image_features, text_features: [batch_size, emb_dim]
        
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        # generate temperatures
        if self.use_temp_net:
            tau_image = self.image_temp_gen(image_features.detach())
            tau_text = self.text_temp_gen(text_features.detach())
        else:
            tau_image = self.tau_I[image_ids]
            tau_text = self.tau_T[text_ids]

        # E_I(x_i)*E_T(t) - E_I(x_i)*E_T(t_i)
        image_diffs = sim - diag_sim[:, None]
        # E_I(x)*E_T(t_i) - E_I(x_i)*E_T(t_i)
        text_diffs = sim - diag_sim[None, :]

        image_diffs_d_temps = (image_diffs / tau_image[:, None]).detach()
        text_diffs_d_temps = (text_diffs / tau_text[None, :]).detach()

        # update b
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_diffs = torch.exp(image_diffs_d_temps - self.b_I[image_ids][:, None]) * self.mask_neg # -b to avoid exp operation overflow
        exp_text_diffs = torch.exp(text_diffs_d_temps - self.b_T[text_ids][None, :]) * self.mask_neg

        g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True)
        g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True)

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        s_I = s_I.clamp(min=self.eps)
        s_T = s_T.clamp(min=self.eps)

        weights_image = exp_image_diffs / s_I
        weights_text = exp_text_diffs / s_T

        image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True)
        text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True)

        total_loss = image_loss.mean() + text_loss.mean()
 
        temp_weight_image = torch.log(s_I / (batch_size-1)) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_diffs_d_temps, dim=1, keepdim=True)
        temp_weight_text = torch.log(s_T / (batch_size-1)) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_diffs_d_temps, dim=0, keepdim=True)

        if self.use_temp_net:
            temp_image_loss = torch.mean(temp_weight_image * tau_image[:, None])
            temp_text_loss = torch.mean(temp_weight_text * tau_text[None, :])

            total_loss += temp_image_loss + temp_text_loss

        else:
            self.u_I[image_ids] = (1.0-self.beta_u) * self.u_I[image_ids] + self.beta_u * temp_weight_image.squeeze().clamp_(min=-self.grad_clip, max=self.grad_clip)
            self.u_T[text_ids] = (1.0-self.beta_u) * self.u_T[text_ids] + self.beta_u * temp_weight_text.squeeze().clamp_(min=-self.grad_clip, max=self.grad_clip)

            self.tau_I[image_ids] = (tau_image - self.eta_init * self.u_I[image_ids]).clamp_(min=self.tau_min, max=self.tau_max)
            self.tau_T[text_ids] = (tau_text - self.eta_init * self.u_T[text_ids]).clamp_(min=self.tau_min, max=self.tau_max)

        return total_loss, tau_image.mean().item(), tau_text.mean().item(), self.eta_init,  \
                temp_weight_image.mean().item(), temp_weight_text.mean().item(), temp_weight_image.max().item(), temp_weight_image.min().item()



"""
    https://github.com/goel-shashank/CyCLIP/blob/52d77af2a5f1a4bff01b4c371d6b98e2d0340137/src/train.py
"""
class CyCLIP_Loss(nn.Module):
    def __init__(self, world_size, temperature, cylambda_1=0.25 , cylambda_2=0.25):
        super(CyCLIP_Loss, self).__init__()

        self.world_size = world_size
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss().cuda()
        self.cylambda_1 = cylambda_1
        self.cylambda_2 = cylambda_2


    def forward(self, image_features, text_features):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        batch_size = len(image_features)

        logits_text_per_image = (image_features @ text_features.t()) / self.temperature
        logits_image_per_text = logits_text_per_image.t()

        target = torch.arange(batch_size).long().cuda()

        # contrastive loss, the same as CLIP
        contrastive_loss = (self.criterion(logits_text_per_image, target) + self.criterion(logits_image_per_text, target)) / 2.0 

        # inmodal_cyclic_loss
        logits_image_per_image = (image_features @ image_features.t()) / self.temperature
        logits_text_per_text = (text_features @ text_features.t()) / self.temperature
        inmodal_cyclic_loss = (logits_image_per_image - logits_text_per_text).square().mean() * (self.temperature ** 2) * batch_size

        # crossmodal_cyclic_loss
        crossmodal_cyclic_loss = (logits_text_per_image - logits_image_per_text).square().mean() * (self.temperature ** 2) * batch_size

        loss = contrastive_loss + self.cylambda_1 * inmodal_cyclic_loss + self.cylambda_2 * crossmodal_cyclic_loss

        return loss


"""
    VICReg
    https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py
"""
def off_diagonal(x):
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    

class VICReg_Loss(nn.Module):
    def __init__(self, world_size, dim_size, sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0):
        super(VICReg_Loss, self).__init__()

        self.world_size = world_size
        self.dim_size = dim_size
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff


    def forward(self, image_features, text_features):
        if self.world_size > 1:
            x = torch.cat(GatherLayer.apply(image_features), dim=0)
            y = torch.cat(GatherLayer.apply(text_features), dim=0)

        batch_size = len(x)

        repr_loss = F.mse_loss(x, y) # invariance term

        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)

        std_x = torch.sqrt(x.var(dim=0) + 0.0001)
        std_y = torch.sqrt(y.var(dim=0) + 0.0001)
        std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2  # variance term

        cov_x = (x.T @ x) / (batch_size - 1)
        cov_y = (y.T @ y) / (batch_size - 1)
        cov_loss = off_diagonal(cov_x).pow_(2).sum().div(
            self.dim_size
        ) + off_diagonal(cov_y).pow_(2).sum().div(self.dim_size)  # covariance term

        loss = (
            self.sim_coeff * repr_loss
            + self.std_coeff * std_loss
            + self.cov_coeff * cov_loss
        )

        return loss


class TempGenerator(torch.nn.Module):
    def __init__(self, feature_dim, M=256, tau_min=0.005, tau_max=1.0, dropout_rate=0.5):
        super(TempGenerator, self).__init__()
        pass

    def forward(self, x):
        pass


# try to use temperature generator in place of individualized temperatures
class iSogCLR_New_v1_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.8, tau_min=0.005, tau_max=1.0, rho_init=6.0, 
                 bsz=128, world_size=8, eps=1e-6, M=64, feature_dim=256):
        
        #Inputs:
        #   N is the number of samples in training set
        #   M is the number prototypes in the temperature generator
        
        super(iSogCLR_New_v1_Loss, self).__init__()
        self.world_size = world_size
        self.gamma = gamma

        self.s_I = torch.zeros(N).cuda()
        self.s_T = torch.zeros(N).cuda()
        self.b_I = torch.zeros(N).cuda()
        self.b_T = torch.zeros(N).cuda()
        self.rho_I = rho_init
        self.rho_T = rho_init
        self.eps = eps
        self.batch_size = bsz
        self.grad_clip = 5.0
        
        self.image_temp_gen = TempGenerator(feature_dim=feature_dim, M=M, tau_min=tau_min, tau_max=tau_max).cuda()
        self.text_temp_gen = TempGenerator(feature_dim=feature_dim, M=M, tau_min=tau_min, tau_max=tau_max).cuda()

        self.neg_num = bsz - 1
        self.mask_neg = (1.0 - torch.eye(bsz)).cuda()


    def forward(self, image_features, text_features, image_ids, text_ids, epoch):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # generate temperatures first
        tau_image = self.image_temp_gen(image_features.detach())
        tau_text = self.text_temp_gen(text_features.detach())

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        ####
        # consider the loss function first
        ####
        # the loss for positve pairs
        pos_term_loss = -2 * diag_sim

        # the loss for negative pairs
        image_temp_term = (sim / tau_image[:, None]).detach()
        text_temp_term = (sim / tau_text[None, :]).detach()

        # employ b to avoid exp operation overflow
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_temp_term, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_temp_term, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_temp_term = torch.exp(image_temp_term - self.b_I[image_ids][:, None]) * self.mask_neg
        exp_text_temp_term = torch.exp(text_temp_term - self.b_T[text_ids][None, :]) * self.mask_neg

        g_I = torch.sum(exp_image_temp_term, dim=1, keepdim=True) / self.neg_num
        g_T = torch.sum(exp_text_temp_term, dim=0, keepdim=True) / self.neg_num

        # print("g_I:", g_I.mean())
        # print("g_T:", g_T.mean())

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        weights_image = exp_image_temp_term / s_I
        weights_text = exp_text_temp_term / s_T

        image_loss = torch.sum(weights_image * sim, dim=1, keepdim=True) / self.neg_num
        text_loss = torch.sum(weights_text * sim, dim=0, keepdim=True) / self.neg_num

        # total loss
        total_loss = image_loss.mean() + text_loss.mean() + pos_term_loss.mean()

        ####
        # compute the loss for temperature generators
        ####
        temp_weight_image = torch.log(s_I) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_temp_term, dim=1, keepdim=True) / self.neg_num
        temp_weight_text = torch.log(s_T) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_temp_term, dim=0, keepdim=True) / self.neg_num

        temp_image_loss = torch.mean(temp_weight_image * tau_image[:, None])
        temp_text_loss = torch.mean(temp_weight_text * tau_text[None, :])

        total_loss += temp_image_loss + temp_text_loss

        return total_loss, tau_image.mean().item(), tau_text.mean().item()



# try to apply DRO on positive pairs
class iSogCLR_New_v2_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.8, tau_init=0.07, tau_min=0.005, tau_max=1.0, 
                 rho_init=6.0, bsz=128, eta_init=0.01, beta_u=0.9, world_size=8, eps=1e-8, lamda_init=1.0):
        
        #Inputs:
        #   N is number of samples in training set
        
        super(iSogCLR_New_v2_Loss, self).__init__()
        self.world_size = world_size
        self.gamma = gamma
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.tau_init = tau_init

        self.s_I = torch.zeros(N).cuda()
        self.s_T = torch.zeros(N).cuda()
        self.tau_I = torch.ones(N).cuda() * self.tau_init
        self.tau_T = torch.ones(N).cuda() * self.tau_init
        self.u_I = torch.zeros(N).cuda()
        self.u_T = torch.zeros(N).cuda()
        self.b_pos = torch.zeros([]).cuda()
        self.b_I = torch.zeros(N).cuda()
        self.b_T = torch.zeros(N).cuda()
        self.lamda = torch.ones([]).cuda() * lamda_init # first assume lamda is positive, which is initialized to 1.0
        self.rho_I = rho_init
        self.rho_T = rho_init
        self.eps = eps
        self.eta_init = eta_init
        self.beta_u = beta_u
        self.batch_size = bsz
        self.grad_clip = 5.0
        self.mask_neg = (1.0 - torch.eye(bsz)).cuda()


    def forward(self, image_features, text_features, image_ids, text_ids, epoch, max_epoch):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        # learnable temperature for each image and text
        tau_image = self.tau_I[image_ids]
        tau_text = self.tau_T[text_ids]

        ####
        # consider the loss function first
        ####
        # the loss for positve pairs
        pos_temp_term = (-2*diag_sim / self.lamda).detach()

        # update b, which is used to prevent overflow
        old_b_pos = self.b_pos
        self.b_pos = torch.maximum(old_b_pos, torch.max(pos_temp_term))

        exp_pos_temp_term = torch.exp(pos_temp_term - self.b_pos)

        if epoch == 0:
            r = torch.mean(exp_pos_temp_term)
        else:
            r = (1.0-self.gamma) * self.r * torch.exp(old_b_pos - self.b_pos) + self.gamma * torch.mean(exp_pos_temp_term)

        diag_weights = exp_pos_temp_term / r
        self.r = r

        pos_term_loss = -2 * diag_weights * diag_sim

        # the loss for negative pairs
        image_temp_term = (sim / tau_image[:, None]).detach()
        text_temp_term = (sim / tau_text[None, :]).detach()

        # employ b to avoid exp operation overflow
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_temp_term, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_temp_term, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_temp_term = torch.exp(image_temp_term - self.b_I[image_ids][:, None]) * self.mask_neg
        exp_text_temp_term = torch.exp(text_temp_term - self.b_T[text_ids][None, :]) * self.mask_neg

        g_I = torch.sum(exp_image_temp_term, dim=1, keepdim=True) / (batch_size-1)
        g_T = torch.sum(exp_text_temp_term, dim=0, keepdim=True) / (batch_size-1)

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        weights_image = exp_image_temp_term / (s_I + self.eps)
        weights_text = exp_text_temp_term / (s_T + self.eps)

        image_loss = torch.sum(weights_image * sim, dim=1, keepdim=True) / (batch_size-1)
        text_loss = torch.sum(weights_text * sim, dim=0, keepdim=True) / (batch_size-1)

        # total loss
        total_loss = image_loss.mean() + text_loss.mean() + pos_term_loss.mean()

        ####
        # compute the gradients of tau_image and tau_text, and update the values of them
        ####
        grad_tau_image = torch.log(s_I) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_temp_term, dim=1, keepdim=True) / (batch_size-1)
        grad_tau_text = torch.log(s_T) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_temp_term, dim=0, keepdim=True) / (batch_size-1)

        self.u_I[image_ids] = (1.0-self.beta_u) * self.u_I[image_ids] + self.beta_u * grad_tau_image.squeeze()
        self.u_T[text_ids] = (1.0-self.beta_u) * self.u_T[text_ids] + self.beta_u * grad_tau_text.squeeze()

        self.tau_I[image_ids] = (tau_image - self.eta_init * self.u_I[image_ids]).clamp_(min=self.tau_min, max=self.tau_max)
        self.tau_T[text_ids] = (tau_text - self.eta_init * self.u_T[text_ids]).clamp_(min=self.tau_min, max=self.tau_max)

        avg_image_tau = self.tau_I[image_ids].mean().item()
        avg_text_tau = self.tau_T[text_ids].mean().item()

        ####
        # compute the gradient of lamda, and update the value of it
        ####
        """
        grad_lamda = torch.log(self.r) - torch.mean(exp_pos_temp_term * pos_temp_term / self.r)
        self.v = (1.0-self.beta_u) * self.v + self.beta_u * grad_lamda.clamp_(min=-self.grad_clip, max=self.grad_clip)
        self.lamda = (self.lamda - self.eta_init * self.v).clamp_(min=self.lamda_min, max=self.lamda_max)
        """

        #return total_loss, avg_image_tau, avg_text_tau, self.eta_init, grad_tau_image.mean().item(), grad_tau_text.mean().item(), old_b_I.mean().item(), old_b_T.mean().item(), self.v.item(), self.lamda.item()
        return total_loss, avg_image_tau, avg_text_tau, self.eta_init, grad_tau_image.mean().item(), grad_tau_text.mean().item(), old_b_I.mean().item(), old_b_T.mean().item(), 0.0, 0.0


"""
    from dixian
"""
class onlineCLR_Loss(nn.Module):
    def __init__(self, temperature=0.01, world_size=8, gamma=0.5):
        """
        Inputs:
           N is number of samples in training set
        """
        super(onlineCLR_Loss, self).__init__()
        self.world_size = world_size
        self.pT = temperature*10
        self.nT = temperature
        
        self.u_p = torch.zeros(1).cuda() 
        self.u_n = torch.zeros(1).cuda()
        self.c_p = torch.zeros(1).cuda()
        self.c_n = torch.zeros(1).cuda() 
             
        self.gamma = gamma

    def forward(self, image_features, text_features):
        if self.world_size > 1:
            hidden1 = torch.cat(GatherLayer.apply(image_features), dim=0)
            hidden2 = torch.cat(GatherLayer.apply(text_features), dim=0)

        batch_size = hidden1.shape[0]
        
        labels = torch.eye(batch_size).cuda() # identity matrix

        logits_ab = torch.matmul(hidden1, hidden2.T)
        logits_ba = torch.matmul(hidden2, hidden1.T)

        #  online contrastive learning
        neg_mask = 1-labels

        neg_logits1 = logits_ab*neg_mask  
        pos_logits1 = logits_ab*labels   
        neg_logits2 = logits_ba*neg_mask
        pos_logits2 = logits_ba*labels   

        max_neg_logits = torch.maximum(torch.max(neg_logits1), torch.max(neg_logits2)).detach()
        max_pos_logits = torch.maximum(torch.max(-pos_logits1), torch.max(-pos_logits2)).detach()

        neg_logits1_exp = torch.exp((neg_logits1-max_neg_logits)/self.nT)*neg_mask  
        pos_logits1_exp = torch.exp((-pos_logits1-max_pos_logits)/self.pT)*labels   
        neg_logits2_exp = torch.exp((neg_logits2-max_neg_logits)/self.nT)*neg_mask
        pos_logits2_exp = torch.exp((-pos_logits2-max_pos_logits)/self.pT)*labels

        self.u_n = (1 - self.gamma) * self.u_n.cuda() * torch.exp((self.c_n-max_neg_logits)/self.nT) + self.gamma * torch.sum(neg_logits1_exp+neg_logits2_exp).detach()
        self.u_p = (1 - self.gamma) * self.u_p.cuda() * torch.exp((self.c_p-max_pos_logits)/self.pT) + self.gamma * torch.sum(pos_logits1_exp+pos_logits2_exp).detach()
        self.c_n = max_neg_logits.cuda()
        self.c_p = max_pos_logits.cuda()

        p_neg_weights1 = (neg_logits1_exp/self.u_n).detach()
        p_pos_weights1 = (pos_logits1_exp/self.u_p).detach()
        p_neg_weights2 = (neg_logits2_exp/self.u_n).detach()
        p_pos_weights2 = (pos_logits2_exp/self.u_p).detach()

        def softmax_cross_entropy_with_logits_v2(pos_logits, pos_weights, neg_logits, neg_weights): 
            expsum_neg_logits = torch.sum(neg_weights*neg_logits)  # loss on negative pairs
            expsum_pos_logits = torch.sum(pos_weights*pos_logits)  # loss on positive pairs
            normalized_logits = expsum_neg_logits - expsum_pos_logits
            return normalized_logits

        loss_a = softmax_cross_entropy_with_logits_v2(pos_logits1, p_pos_weights1, neg_logits1, p_neg_weights1)
        loss_b = softmax_cross_entropy_with_logits_v2(pos_logits2, p_pos_weights2, neg_logits2, p_neg_weights2)
        loss = (loss_a + loss_b).mean()

        return loss





class iSogCLR_TC_Loss(nn.Module):
    """
    iSogCLR (learned temperatures) with an optional tau-consistent memory (our novelty, see SogCLR_FN_Loss).

    iSogCLR learns a temperature per sample (or one shared temperature with shared_tau=True) by descending
        tau * (log mean_j exp(d_ij / tau) + rho)
    Its moving-average memory s_i is measured at tau_i, but tau_i changes after every visit, so plain iSogCLR
    mixes estimates taken at different temperatures, and its monotone running max b goes stale. With
    tau_consistent=True the memory is stored as L_i = log(s_i) + b_i together with the tau it was measured at,
    and converted to the current tau on read: (L + log n) * tau_old / tau_new - log n.
    The tau update rule follows iSogCLR_New_Loss (moving-average gradient u, clipped, step eta, clamp to range).
    """
    def __init__(self, N=2900000, gamma=0.8, tau_init=0.01, bsz=128, rho=8.0, eta=1e-5, beta_u=0.5,
                 grad_clip=5.0, tau_min=0.005, tau_max=0.05, shared_tau=False, tau_consistent=False,
                 world_size=1, device=None):
        super(iSogCLR_TC_Loss, self).__init__()
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.world_size = world_size
        self.gamma, self.rho, self.eta, self.beta_u, self.grad_clip = gamma, rho, eta, beta_u, grad_clip
        self.tau_min, self.tau_max = tau_min, tau_max
        self.shared_tau, self.tau_consistent = shared_tau, tau_consistent
        self.mask_neg = (1.0 - torch.eye(bsz)).to(device)
        n_tau = 1 if shared_tau else N
        self.tau_I = torch.full((n_tau,), float(tau_init), device=device)
        self.tau_T = torch.full((n_tau,), float(tau_init), device=device)
        self.u_I = torch.zeros(n_tau, device=device)
        self.u_T = torch.zeros(n_tau, device=device)
        self.s_I = torch.zeros(N, device=device)      # plain mode: s relative to b
        self.s_T = torch.zeros(N, device=device)
        self.b_I = torch.zeros(N, device=device)
        self.b_T = torch.zeros(N, device=device)
        self.L_I = torch.zeros(N, device=device)      # tau-consistent mode: log(mean exp(d / tau_mem))
        self.L_T = torch.zeros(N, device=device)
        self.m_I = torch.full((N,), float(tau_init), device=device)   # tau the memory was measured at
        self.m_T = torch.full((N,), float(tau_init), device=device)
        self.eps = 1e-14
        self.last_tau = float(tau_init)

    def _taus(self, ids, which):
        t = self.tau_I if which == 'I' else self.tau_T
        return t.expand(len(ids)) if self.shared_tau else t[ids]

    @torch.no_grad()
    def _memory(self, d_t, ids, tau, epoch, dim, which):
        """Returns exp(d_t - b) (masked), the moving average s (same scale) and b. d_t = diffs / tau, anchors along dim."""
        mask = self.mask_neg[:d_t.shape[0], :d_t.shape[0]]
        n = mask.sum(dim=dim)
        bcast = (lambda v: v[:, None]) if dim == 1 else (lambda v: v[None, :])
        if self.tau_consistent:
            L, M = (self.L_I, self.m_I) if which == 'I' else (self.L_T, self.m_T)
            L_old = (L[ids] + torch.log(n)) * (M[ids] / tau) - torch.log(n)
            row_max = d_t.masked_fill(mask <= 0, float('-inf')).amax(dim=dim)
            b = torch.maximum(row_max, L_old) if epoch > 0 else row_max
            e = torch.exp(d_t - bcast(b)) * mask
            g = e.sum(dim=dim) / n
            s = g if epoch == 0 else (1 - self.gamma) * torch.exp(L_old - b) + self.gamma * g
            L[ids] = torch.log(s.clamp(min=1e-30)) + b
            M[ids] = tau
        else:
            S, B = (self.s_I, self.b_I) if which == 'I' else (self.s_T, self.b_T)
            old_b = B[ids]
            b = torch.maximum(d_t.masked_fill(mask <= 0, float('-inf')).amax(dim=dim), old_b)
            B[ids] = b
            e = torch.exp(d_t - bcast(b)) * mask
            g = e.sum(dim=dim) / n
            s = g if epoch == 0 else (1 - self.gamma) * S[ids] * torch.exp(old_b - b) + self.gamma * g
            S[ids] = s
        return e, bcast(s), bcast(b), bcast(n)

    def forward(self, image_features, text_features, image_ids, text_ids, epoch):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)
        image_features, text_features = image_features.float(), text_features.float()
        sim = image_features @ text_features.t()
        diag = torch.diagonal(sim)
        image_diffs = sim - diag[:, None]
        text_diffs = sim - diag[None, :]
        tau_i = self._taus(image_ids, 'I')
        tau_t = self._taus(text_ids, 'T')
        d_I = (image_diffs / tau_i[:, None]).detach()
        d_T = (text_diffs / tau_t[None, :]).detach()

        e_I, s_I, b_I, n_I = self._memory(d_I, image_ids, tau_i, epoch, 1, 'I')
        e_T, s_T, b_T, n_T = self._memory(d_T, text_ids, tau_t, epoch, 0, 'T')
        w_I = e_I / s_I.clamp(min=self.eps)
        w_T = e_T / s_T.clamp(min=self.eps)
        loss = (torch.sum(w_I * image_diffs, dim=1, keepdim=True) / n_I).mean() + \
               (torch.sum(w_T * text_diffs, dim=0, keepdim=True) / n_T).mean()

        with torch.no_grad():   # d/dtau of tau * (log mean exp(d / tau) + rho), with the memory as the estimate
            gw_I = (torch.log(s_I.clamp(min=self.eps)) + b_I + self.rho - torch.sum(w_I * d_I, dim=1, keepdim=True) / n_I).squeeze(1)
            gw_T = (torch.log(s_T.clamp(min=self.eps)) + b_T + self.rho - torch.sum(w_T * d_T, dim=0, keepdim=True) / n_T).squeeze(0)
            gw_I = gw_I.clamp(-self.grad_clip, self.grad_clip)
            gw_T = gw_T.clamp(-self.grad_clip, self.grad_clip)
            for tau, u, gw, ids in ((self.tau_I, self.u_I, gw_I, image_ids), (self.tau_T, self.u_T, gw_T, text_ids)):
                if self.shared_tau:
                    u.mul_(1 - self.beta_u).add_(self.beta_u * gw.mean())
                    tau.sub_(self.eta * u).clamp_(self.tau_min, self.tau_max)
                else:
                    u[ids] = (1 - self.beta_u) * u[ids] + self.beta_u * gw
                    tau[ids] = (tau[ids] - self.eta * u[ids]).clamp(self.tau_min, self.tau_max)
            self.last_tau = 0.5 * (tau_i.mean() + tau_t.mean()).item()
        return loss, 0.0, 0.0
