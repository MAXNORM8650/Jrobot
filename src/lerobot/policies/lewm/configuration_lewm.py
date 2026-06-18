"""LeWM policy config for LeRobot.

Defaults match the §4.27 leader from the LeWM PushT sweep: the
`arc_d4_f2` FD-Taylor variant (δ_θ depth=4, f_φ depth=2, gated=True).
Override via `--policy.<field>=...` at the CLI.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig


@PreTrainedConfig.register_subclass("lewm")
@dataclass
class LeWMConfig(PreTrainedConfig):
    """Configuration for LeWMPolicy.

    The policy wraps the existing LeWM world-model code from `le-wm/`
    (jepa.JEPA, module.ARPredictor, module.Embedder, module.MLP) and adds
    a LeRobot-compatible forward/select_action interface.
    """

    # ---- LeRobot I/O contract ---------------------------------------- #
    # Number of past observation frames the policy looks at. This is the
    # "history_size" in LeWM terminology — the predictor sees H · K tokens
    # per sample (K = num cameras).
    n_obs_steps: int = 3

    # Number of action steps the policy returns per invocation (consumed by
    # the env loop before the next select_action call). For BC-style chunks
    # this is the "n_action_steps" knob; for CEM-MPC it is the receding
    # horizon executed before replanning.
    chunk_size: int = 16
    n_action_steps: int = 8

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # ---- Encoder (HF ViT-tiny via stable_pretraining) ---------------- #
    img_size: int = 224
    patch_size: int = 14
    embed_dim: int = 192          # ViT-tiny hidden dim
    num_cameras: int = 1          # 1 for PushT, 2 for LIBERO (agent + wrist)

    # ---- Predictor (ARPredictor + FD-Taylor; §4.27 arc_d4_f2 leader)- #
    predictor_depth: int = 4
    predictor_heads: int = 16
    predictor_mlp_dim: int = 2048
    predictor_dim_head: int = 64
    predictor_dropout: float = 0.1
    predictor_gated: bool = True
    predictor_gated_mode: str = "sum"

    # FD-Taylor branch (None disables → falls back to plain ARPredictor).
    taylor_tx_fd: bool = True
    taylor_tx_fd_depth: int = 2
    taylor_tx_fd_heads: int = 16
    taylor_tx_fd_mlp: int = 2048
    taylor_tx_fd_dim_head: int = 64
    taylor_tx_fd_stencil: int = 2  # 2-pt central (O(ε²)) or 5-pt (O(ε⁴))
    taylor_tx_fd_direct: bool = False  # bypass FD formula, return f_φ raw

    # ---- Projector + pred_proj MLPs --------------------------------- #
    projector_hidden_dim: int = 2048
    pred_proj_hidden_dim: int = 2048

    # ---- Loss ------------------------------------------------------- #
    sigreg_weight: float = 0.09    # §4.27 default
    pred_loss_weight: float = 1.0

    # ---- Inference (CEM) -------------------------------------------- #
    # Only used by select_action; ignored during training.
    cem_n_samples: int = 300
    cem_n_steps: int = 30
    cem_topk: int = 30
    cem_var_scale: float = 1.0
    # If True, select_action expects batch["observation.goal_image"]
    # populated by an env wrapper. If False, select_action raises — useful
    # while we wire the goal-image plumbing for each env.
    require_goal_image: bool = True

    # ---- Training preset -------------------------------------------- #
    # Match le-wm/config/train/lewm.yaml: lr=5e-5, weight_decay=1e-3,
    # grad_clip=1.0. The original le-wm sbatch sweeps use lr=2e-4 plus an
    # 8-GPU DDP effective batch of 1024, which trains stably; at single-GPU
    # bs=64 the same LR diverges (verified empirically on job 75230). Keep
    # the conservative defaults here; users can override at the CLI.
    optimizer_lr: float = 5e-5
    optimizer_weight_decay: float = 1e-3
    optimizer_grad_clip_norm: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) must be <= "
                f"chunk_size ({self.chunk_size})."
            )
        if self.taylor_tx_fd_stencil not in (2, 5):
            raise ValueError(
                f"taylor_tx_fd_stencil must be 2 or 5, got "
                f"{self.taylor_tx_fd_stencil}."
            )

    # ---- LeRobot integration hooks ---------------------------------- #
    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return None

    def validate_features(self) -> None:
        # Require at least one image input.
        if not self.image_features:
            raise ValueError(
                "LeWMPolicy requires at least one image input feature "
                "(e.g. observation.image). None found."
            )
        # Action feature must exist.
        if "action" not in self.output_features:
            raise ValueError("LeWMPolicy requires an 'action' output feature.")

    @property
    def observation_delta_indices(self) -> list[int]:
        # H past frames (history window) + 1 future target frame, so the
        # JEPA loss can compare ẑ_{t+1} against the encoded ground-truth
        # next-step latent. Matches le-wm's num_steps = num_preds(1) + H.
        return list(range(1 - self.n_obs_steps, 2))

    @property
    def action_delta_indices(self) -> list[int]:
        # Action chunk starts at the current step.
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None
