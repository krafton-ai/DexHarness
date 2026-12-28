"""Shared arm-lag override for the episode launcher and standalone policy."""


def add_arm_lag_options(parser):
    parser.add_argument("--disable-arm-lag-stop", action="store_true", default=None,
                        help="Keep unexpected fingertip stops only.")


def arm_lag_enabled(cfg, disable_arm_lag_stop):
    """Resolve a CLI or Python override. Contact stops must also be active."""
    if disable_arm_lag_stop is not None:
        return not disable_arm_lag_stop
    return cfg["arm_lag_stop"]
