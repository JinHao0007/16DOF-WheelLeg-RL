"""370/373 observations, 16 actions, maximum joint-side torque 60/19 Nm."""
from .core import BlockageConfig, MotorLoadEncoder, ExternalMotorFeedback, FeedbackUnavailable
from .spec import get_obs_spec, get_action_spec, get_robot_spec
from .actions import apply_unified_actions, validate_action_contract
from .observations import apply_motor_load_obs, validate_motor_load_contract

__all__ = ['BlockageConfig','MotorLoadEncoder','ExternalMotorFeedback','FeedbackUnavailable',
           'get_obs_spec','get_action_spec','get_robot_spec','apply_unified_actions',
           'validate_action_contract','apply_motor_load_obs','validate_motor_load_contract']
