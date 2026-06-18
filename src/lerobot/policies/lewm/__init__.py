"""LeWM policy plugin for LeRobot.

Wraps the existing LeWM world-model architecture (JEPA encoder + ARPredictor
with FD-Taylor predictor, defined in ../../../../../../le-wm/) as a
LeRobot-compatible policy class. Inference path defaults to
**World Model + CEM** (option B from the design discussion): the policy
encodes the current observation, then runs CEM internally to find an action
sequence whose predicted-latent-rollout best matches a goal latent.
"""

from .configuration_lewm import LeWMConfig
from .modeling_lewm import LeWMPolicy

__all__ = ["LeWMConfig", "LeWMPolicy"]
