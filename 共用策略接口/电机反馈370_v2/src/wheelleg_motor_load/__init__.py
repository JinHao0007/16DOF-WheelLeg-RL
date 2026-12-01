"""Versioned motor-feedback observations; legacy U-346 remains untouched."""
from .core import BlockageConfig, MotorLoadEncoder, ExternalMotorFeedback, FeedbackUnavailable
from .spec import get_motor_load_obs_spec
from .observations import apply_motor_load_obs, validate_motor_load_contract

__all__=['BlockageConfig','MotorLoadEncoder','ExternalMotorFeedback','FeedbackUnavailable',
         'get_motor_load_obs_spec','apply_motor_load_obs','validate_motor_load_contract']
