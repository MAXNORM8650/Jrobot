"""LeWMPolicy — LeWM-as-world-model wrapped in LeRobot's PreTrainedPolicy.

Design (option B from the design discussion):
    Training: standard JEPA loss — encode context + target frames with a
    shared ViT-tiny encoder; predict the target-frame latent from the
    context-frame latents + action sequence using ARPredictor (FD-Taylor
    branch enabled by default to match the §4.27 leader); MSE between the
    predicted and target latents, plus a SigReg term to prevent collapse.
    No action head.

    Inference (select_action): Encode the current obs window. Encode a goal
    image (must be supplied in batch["observation.goal_image"], typically
    populated by an env wrapper — see require_goal_image flag). Sample
    `cem_n_samples` action sequences, roll out the world model
    autoregressively for `chunk_size` steps, pick the sequence whose
    terminal latent is closest to the goal latent in L2. Return the first
    `n_action_steps` actions; LeRobot's eval loop will replan when the
    action buffer drains.

The model code itself (`jepa.JEPA`, `module.ARPredictor`, etc.) lives in
`le-wm/` and is imported via a sys.path prepend at module load time — we
do NOT duplicate the architecture here so any change in le-wm/ flows
through to LeRobot training automatically.
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# --- Reuse the existing LeWM code -------------------------------------- #
_LE_WM = Path(__file__).resolve().parents[5] / "le-wm"
if str(_LE_WM) not in sys.path:
    sys.path.insert(0, str(_LE_WM))
assert (_LE_WM / "jepa.py").exists(), (
    f"Expected le-wm code at {_LE_WM}, but jepa.py not found. The lewm "
    "policy plugin imports JEPA/ARPredictor/etc from there directly."
)

from jepa import JEPA                    # noqa: E402
from module import ARPredictor, Embedder, MLP  # noqa: E402
from transformers import ViTConfig, ViTModel  # noqa: E402


_VIT_SIZE_CONFIGS = {
    "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
    "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
    "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
}


def _build_vit_tiny(image_size: int, patch_size: int) -> ViTModel:
    """Local reimpl of stable_pretraining.backbone.utils.vit_hf("tiny", ...).

    Avoids pulling stable_pretraining into the lerobot venv just for the
    config dictionary. Matches the le-wm/config/train/model/lewm.yaml
    encoder defaults: ViT-tiny (192-dim, 12L, 3 heads), patch_size 14,
    image_size 224, not pretrained, no mask token.
    """
    cfg = ViTConfig(
        image_size=image_size,
        patch_size=patch_size,
        use_mask_token=False,
        **_VIT_SIZE_CONFIGS["tiny"],
    )
    return ViTModel(cfg, add_pooling_layer=False)

from lerobot.policies.pretrained import PreTrainedPolicy  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_IMAGES  # noqa: E402

from .configuration_lewm import LeWMConfig  # noqa: E402


class LeWMPolicy(PreTrainedPolicy):
    """LeWM as a LeRobot policy. World model + CEM at inference."""

    config_class = LeWMConfig
    name = "lewm"

    def __init__(self, config: LeWMConfig, **kwargs) -> None:
        super().__init__(config)
        config.validate_features()
        self.config = config

        # Build the JEPA stack to match le-wm/config/train/model/lewm.yaml.
        encoder = _build_vit_tiny(
            image_size=config.img_size, patch_size=config.patch_size,
        )

        # Action encoder: pulls action_dim from output_features (LeRobot
        # populates this from the dataset metadata before instantiation).
        action_dim = config.output_features[ACTION].shape[-1]
        action_encoder = Embedder(input_dim=action_dim, emb_dim=config.embed_dim)

        # Predictor (ARPredictor) with the FD-Taylor branch.
        num_tokens = config.n_obs_steps * config.num_cameras
        predictor_kwargs: dict[str, Any] = dict(
            num_frames=num_tokens,
            input_dim=config.embed_dim,
            hidden_dim=config.embed_dim,
            output_dim=config.embed_dim,
            depth=config.predictor_depth,
            heads=config.predictor_heads,
            mlp_dim=config.predictor_mlp_dim,
            dim_head=config.predictor_dim_head,
            dropout=config.predictor_dropout,
            emb_dropout=0.0,
            delta=False,
            gated=config.predictor_gated,
            gated_mode=config.predictor_gated_mode,
        )
        if config.taylor_tx_fd:
            predictor_kwargs.update(
                taylor_tx_fd=True,
                taylor_tx_fd_depth=config.taylor_tx_fd_depth,
                taylor_tx_fd_heads=config.taylor_tx_fd_heads,
                taylor_tx_fd_mlp=config.taylor_tx_fd_mlp,
                taylor_tx_fd_dim_head=config.taylor_tx_fd_dim_head,
                taylor_tx_fd_stencil=config.taylor_tx_fd_stencil,
                taylor_tx_fd_direct=config.taylor_tx_fd_direct,
            )
        predictor = ARPredictor(**predictor_kwargs)

        projector = MLP(
            input_dim=config.embed_dim,
            output_dim=config.embed_dim,
            hidden_dim=config.projector_hidden_dim,
            norm_fn=lambda d: nn.BatchNorm1d(d),
        )
        pred_proj = MLP(
            input_dim=config.embed_dim,
            output_dim=config.embed_dim,
            hidden_dim=config.pred_proj_hidden_dim,
            norm_fn=lambda d: nn.BatchNorm1d(d),
        )

        self.world_model = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_encoder=action_encoder,
            projector=projector,
            pred_proj=pred_proj,
        )

        # SIGReg constants (Epps-Pulley statistic). Registered in __init__
        # so .to(device) propagates them; lazy registration in forward()
        # leaves them on CPU after the policy is already on GPU.
        knots = 17
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("_sigreg_t", t)
        self.register_buffer("_sigreg_phi", window)
        self.register_buffer("_sigreg_weights", weights * window)

        self._action_queue: deque = deque(maxlen=self.config.n_action_steps)

    # ---- LeRobot policy contract ------------------------------------ #

    def get_optim_params(self) -> list[dict]:
        return [{"params": [p for p in self.parameters() if p.requires_grad]}]

    def reset(self) -> None:
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    # ---- Helpers ---------------------------------------------------- #

    def _gather_image_keys(self, batch: dict) -> list[str]:
        """Camera keys for the JEPA encoder, ordered deterministically.

        LeWM expects 'pixels' first, then 'pixels_*' alphabetically. LeRobot
        names cameras 'observation.image', 'observation.image2', etc. so
        we rename when packing.
        """
        keys = sorted(k for k in self.config.image_features.keys())
        return keys

    def _pack_jepa_info(self, batch: dict, with_target_frame: bool) -> dict:
        """Convert a LeRobot batch into the dict shape JEPA.encode expects.

        Input batch shapes (LeRobot convention):
            observation.image{,2,...}: (B, T_obs, C, H, W)
            action:                    (B, T_act, action_dim)

        LeWM convention inside JEPA.encode:
            pixels:                    (B, T, C, H, W)    -- first key
            pixels_<name>:             (B, T, C, H, W)    -- extra cams
            action:                    (B, T, action_dim)

        We send T_obs+1 frames (history + one target) so the predictor's
        ẑ at the last position can be compared against the encoded target
        frame at +1.
        """
        info: dict = {}
        cam_keys = self._gather_image_keys(batch)
        for i, k in enumerate(cam_keys):
            pix = batch[k]
            if not with_target_frame:
                pix = pix
            info[("pixels" if i == 0 else f"pixels_{k.split('.')[-1]}")] = pix
        if "action" in batch:
            info["action"] = batch["action"]
        return info

    # ---- Training --------------------------------------------------- #

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        """LeWM loss — mirrors le-wm/sw_lewm_train.py::lejepa_forward.

        Token-unit slicing (K = num_cameras, H = history_size,
        n_preds = 1):
            emb         : (B, (H+n_preds)*K, D)  encoded by JEPA
            ctx_emb     = emb[:, :H*K]                   (B, H*K, D)
            tgt_emb     = emb[:, n_preds*K:]             (B, H*K, D)   one-step-shifted
            pred_emb    = predict(ctx_emb, ctx_act)      (B, H*K, D)
            pred_loss   = mean((pred_emb - tgt_emb) ** 2)

        Note: LeWM does NOT detach the target — gradients flow back through
        the encoder on both sides, regularizing the representation.
        """
        # LeRobot sometimes emits NaN actions at episode boundaries; LeWM
        # zeros them rather than masking the loss.
        if "action" in batch:
            batch = dict(batch)
            batch["action"] = torch.nan_to_num(batch["action"], 0.0)

        info = self._pack_jepa_info(batch, with_target_frame=True)
        info = self.world_model.encode(info)
        emb = info["emb"]                  # (B, (H+1)*K, D)
        act_emb = info["act_emb"]          # (B, T_act, A)
        K = info["num_cameras"]
        H = self.config.n_obs_steps
        n_preds = 1

        ctx_tokens = H * K
        pred_tokens = n_preds * K

        ctx_emb = emb[:, :ctx_tokens]      # (B, H*K, D)
        tgt_emb = emb[:, pred_tokens:]     # (B, H*K, D) — shifted by n_preds*K

        # Align actions with context tokens; if K > 1 each timestep's action
        # repeats K times to match the time-interleaved camera layout.
        ctx_act = act_emb[:, :H]           # (B, H, A)
        if K > 1:
            from einops import repeat
            ctx_act = repeat(ctx_act, "b t a -> b (t k) a", k=K)

        pred_emb = self.world_model.predict(ctx_emb, ctx_act)  # (B, H*K, D)

        # Loss over ALL prediction positions — H * K times more signal than
        # comparing only the terminal token.
        pred_loss = (pred_emb - tgt_emb).pow(2).mean()

        # SIGReg — the proper Sketch Isotropic Gaussian (Epps-Pulley) form.
        # Input layout is (T, B, D) per stable_worldmodel.wm.loss.SIGReg.
        sigreg = self._sig_reg(emb.transpose(0, 1))

        loss = (self.config.pred_loss_weight * pred_loss
                + self.config.sigreg_weight * sigreg)
        return loss, {
            "pred_loss": pred_loss.item(),
            "sigreg": sigreg.item(),
        }

    def _sig_reg(self, proj: Tensor) -> Tensor:
        """Sketch Isotropic Gaussian Regularizer (Epps-Pulley statistic).

        Reimpl of stable_worldmodel.wm.loss.SIGReg so we don't need to pull
        stable_worldmodel into the lerobot venv. Reference:
        https://arxiv.org/abs/2511.08544

            proj: (T, B, D)
        """
        num_proj = 1024
        D = proj.size(-1)
        A = torch.randn(D, num_proj, device=proj.device, dtype=proj.dtype)
        A = A.div_(A.norm(p=2, dim=0))
        # Project, multiply by knot grid -> (T, B, num_proj, knots)
        x_t = (proj @ A).unsqueeze(-1) * self._sigreg_t
        # Mean over batch (-3), compare to standard-normal char func.
        err = (x_t.cos().mean(-3) - self._sigreg_phi).square() \
            + x_t.sin().mean(-3).square()
        statistic = (err @ self._sigreg_weights) * proj.size(-2)
        return statistic.mean()

    # ---- Inference -------------------------------------------------- #

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """Single action via CEM-MPC on the latent world model.

        Drains an internal action buffer; replans when empty.
        """
        if len(self._action_queue) == 0:
            chunk = self.predict_action_chunk(batch)  # (B, n_action_steps, A)
            for t in range(chunk.shape[1]):
                self._action_queue.append(chunk[:, t])
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """CEM planning loop producing `n_action_steps` actions."""
        if self.config.require_goal_image and "observation.goal_image" not in batch:
            raise RuntimeError(
                "LeWMPolicy.select_action requires "
                "batch['observation.goal_image']. Either set "
                "config.require_goal_image=False or wrap the eval env so "
                "it populates the goal frame at reset."
            )

        # Encode current obs window.
        info = self._pack_jepa_info(batch, with_target_frame=False)
        info = self.world_model.encode(info)
        ctx_emb = info["emb"]                     # (B, H*K, D)
        K = info["num_cameras"]

        # Encode goal image into the same latent space.
        goal_pix = batch["observation.goal_image"]
        if goal_pix.dim() == 4:                     # (B, C, H, W) → (B, 1, C, H, W)
            goal_pix = goal_pix.unsqueeze(1)
        goal_info = {"pixels": goal_pix}
        goal_info = self.world_model.encode(goal_info)
        z_goal = goal_info["emb"][:, -1:]           # (B, 1, D)

        # CEM over a `chunk_size`-step action sequence.
        B = ctx_emb.shape[0]
        T = self.config.chunk_size
        A = self.config.output_features[ACTION].shape[-1]
        device = ctx_emb.device

        mu = torch.zeros(B, T, A, device=device)
        sigma = torch.ones(B, T, A, device=device) * self.config.cem_var_scale

        N = self.config.cem_n_samples
        topk = self.config.cem_topk
        for _ in range(self.config.cem_n_steps):
            samples = mu[:, None] + sigma[:, None] * torch.randn(
                B, N, T, A, device=device
            )                                       # (B, N, T, A)
            cost = self._rollout_cost(ctx_emb, samples, z_goal, K)
            top_idx = cost.topk(topk, dim=1, largest=False).indices  # (B, K)
            top = torch.gather(
                samples, 1, top_idx[:, :, None, None].expand(-1, -1, T, A)
            )                                       # (B, topk, T, A)
            mu = top.mean(dim=1)
            sigma = top.std(dim=1) + 1e-4

        return mu[:, : self.config.n_action_steps]

    def _rollout_cost(
        self, ctx_emb: Tensor, samples: Tensor, z_goal: Tensor, K: int
    ) -> Tensor:
        """Score N action sequences per env by terminal latent distance.

        ctx_emb: (B, H*K, D)
        samples: (B, N, T, A)
        z_goal : (B, 1, D)
        Returns: (B, N) MSE cost.
        """
        B, N, T, A = samples.shape
        D = ctx_emb.shape[-1]
        emb = ctx_emb.unsqueeze(1).expand(B, N, -1, D).reshape(B * N, -1, D)
        act = samples.reshape(B * N, T, A)

        H = self.config.n_obs_steps  # token-frame budget the predictor sees
        for t in range(T):
            act_emb = self.world_model.action_encoder(act[:, : t + 1])
            ctx_take = max(0, H * K - 1)
            emb_trunc = emb[:, -(ctx_take + 1):]
            act_trunc = act_emb[:, -(ctx_take + 1):]
            pred = self.world_model.predict(emb_trunc, act_trunc)[:, -1:]
            emb = torch.cat([emb, pred], dim=1)

        z_final = emb[:, -1:]                       # (B*N, 1, D)
        z_goal_exp = z_goal.unsqueeze(1).expand(B, N, 1, D).reshape(B * N, 1, D)
        cost = F.mse_loss(z_final, z_goal_exp, reduction="none").mean(dim=(-1, -2))
        return cost.view(B, N)
