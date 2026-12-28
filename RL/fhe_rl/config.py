"""
Configuration file for FHE RL Agent
Contains model paths, tokenizer settings, and other configuration parameters.

To plug in a new agent (e.g. a multi-objective one), copy your files into
fhe_rl/ (env_xxx.py, policy_xxx.py, wrappers_xxx.py) and point the entries
in COMPONENT_CONFIG to them. Training, testing, and run all resolve these
classes through get_env_class() / get_policy_class() / get_wrapper_class(),
so no function signatures need to change:

    COMPONENT_CONFIG = {
        "env_class": "fhe_rl.env_mo.MultiObjectiveEnv",
        "policy_class": "fhe_rl.policy_mo.MultiObjectivePolicy",
        "wrapper_class": "fhe_rl.wrappers_mo.MultiObjectiveWrapper",  # or None
    }
"""

import importlib
from pathlib import Path
import torch
import enum
from typing import Union


class RLAlgorithm(enum.Enum):
    PPO = "PPO"
    LAGRANGIAN_PPO = "LAGRANGIAN_PPO"


class EmbeddingsModelType(enum.Enum):
    TRANSFORMER_AUTOENCODER = "TRANSFORMER_AUTOENCODER"
    GNN_AUTOENCODER = "GNN_AUTOENCODER"


class ConstraintMethod(enum.Enum):
    """Constraint enforcement method for multi-budget training."""
    NONE = "none"                                # Pure PPO, no constraint
    LAGRANGIAN_OD_OV = "lagrangian_od_ov"        # ON_DONE + ON_VIOLATION (current stable)
    LAGRANGIAN_PERSTEP = "lagrangian_perstep"    # Per-step violation penalty
    LAGRANGIAN_ALWAYS_DONE = "lagrangian_always_done"  # Always penalize at terminal
    MARGIN_BARRIER = "margin_barrier"            # Margin obs + hard terminal penalty
    NOISE_MASKING = "noise_masking"              # Budget-aware action masking via noise estimation
    NATO_SC = "nato_sc"                          # Noise-Aware Trajectory Optimization + Safety Checkpointing
    LAGRANGIAN_PID = "lagrangian_pid"            # PID-controlled adaptive multiplier             


# Base paths
PROJECT_ROOT = Path(__file__).parent.parent  # Go up to RL/ directory
FHE_RL_DIR = Path(__file__).parent

# Model paths configuration
MODEL_PATHS = {
    "agent_model": FHE_RL_DIR / "trained_models" / "agent_dynamic_llm_data.zip",
    "unified_agent_model": FHE_RL_DIR / "trained_models" / "unified_joint_noise_19038296_best_4.6M.zip",
    "unified_stage1_ops_model": FHE_RL_DIR / "trained_models" / "<your_stage1_ops>.zip",            # <- your file
    "unified_stage2_rotations_model": FHE_RL_DIR / "trained_models" / "<your_stage2_rotations>.zip", # <- your file
    "mo_agent_model": FHE_RL_DIR / "trained_models" / "agent_pareto_2_full.zip",
    "gnn_agent_model": FHE_RL_DIR / "trained_models" / "agent_lppo_14848346.zip",
    "gnn_embeddings_model": FHE_RL_DIR / "trained_models" / "embeddings_gnn_model_epoch_100.pth",
    "dynamic_embeddings_model": FHE_RL_DIR / "trained_models" / "embeddings_ROT_15_32_5m_10742576.pth",
    "bpe_embeddings_model": FHE_RL_DIR / "trained_models" / "model_Transformer_BPE_ddp_jobid_epoch_5000000.pth",
    "bpe_tokenizer": FHE_RL_DIR / "trained_models" / "bpe_tokenizer.pkl",
}

# Tokenizer configuration
TOKENIZER_CONFIG = {
    "use_bpe": False,  # Set to True to use BPE tokenizer, False for dynamic tokenizer
    "default_vocab_size": 1000,  # Default vocab size (not used but just for safety)"
    "auto_detect_vocab": True,   # Automatically detect vocab size from model
}

# Agent configuration
AGENT_CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "algorithm": RLAlgorithm.LAGRANGIAN_PPO,
    "embeddings_model_type": EmbeddingsModelType.TRANSFORMER_AUTOENCODER,
}

# Dotted paths resolved at runtime. Change these to swap env/policy/wrapper
# without changing train/test/run function signatures.
# wrapper_class values:
#   "auto"        -> pick the Lagrangian wrapper matching the constraint
#                    method (current behavior)
#   None          -> train without any VecEnv wrapper
#   "pkg.mod.Cls" -> custom VecEnvWrapper class (e.g. multi-objective reward)

FRAMEWORKS = {
    "constrained": dict(
        env="fhe_rl.env.fheEnv",
        policy="fhe_rl.policy.HierarchicalMaskablePolicy",
        wrapper="auto",
        model_key="agent_model",
        pref_mode="single",
        embeddings_model_type=EmbeddingsModelType.TRANSFORMER_AUTOENCODER,  # same as your current default
    ),
    "morl": dict(
        env="fhe_rl.env_mo.fheEnvMO",
        policy="fhe_rl.policy_mo.HierarchicalMaskablePolicyMO",
        wrapper=None,
        model_key="mo_agent_model",
        pref_mode="pareto",
        embeddings_model_type=EmbeddingsModelType.TRANSFORMER_AUTOENCODER,
    ),
    "unified": dict(
        env="fhe_rl.env_unified.fheEnvUnified",
        policy="fhe_rl.policy.HierarchicalMaskablePolicy",
        wrapper="auto",
        model_key="unified_agent_model",
        pref_mode="pareto",
        embeddings_model_type=EmbeddingsModelType.GNN_AUTOENCODER,
    ),
    "baseline": dict(
        env="fhe_rl.baseline.env_baseline.fheEnv",
        policy="fhe_rl.baseline.policy_baseline.HierarchicalMaskablePolicy",
        wrapper="auto",
        model_key="agent_model",
        pref_mode="single",
        embeddings_model_type=EmbeddingsModelType.TRANSFORMER_AUTOENCODER,
    ),
}

# Default stays "constrained", so existing behavior is unchanged
COMPONENT_CONFIG = {
    "env_class": "fhe_rl.env.fheEnv",
    "policy_class": "fhe_rl.policy.HierarchicalMaskablePolicy",
    "wrapper_class": "auto",
}
_CURRENT_FRAMEWORK = "constrained"


def set_framework(framework_name: str):
    """
    Select the framework. Updates COMPONENT_CONFIG from the FRAMEWORKS registry.
    Supported: 'constrained', 'morl', 'unified', 'baseline' ('mo' is a legacy alias for 'morl').
    """
    global _CURRENT_FRAMEWORK
    if framework_name == "mo":
        framework_name = "morl"
    if framework_name not in FRAMEWORKS:
        raise ValueError(
            f"Unknown framework: {framework_name}. Choose from {list(FRAMEWORKS)}"
        )
    spec = FRAMEWORKS[framework_name]
    COMPONENT_CONFIG["env_class"] = spec["env"]
    COMPONENT_CONFIG["policy_class"] = spec["policy"]
    COMPONENT_CONFIG["wrapper_class"] = spec["wrapper"]
    AGENT_CONFIG["embeddings_model_type"] = spec["embeddings_model_type"]
    _CURRENT_FRAMEWORK = framework_name


def get_framework() -> str:
    return _CURRENT_FRAMEWORK


def get_framework_spec() -> dict:
    return FRAMEWORKS.get(_CURRENT_FRAMEWORK, FRAMEWORKS["constrained"])

def get_model_path(model_key):
    """
    Get the path for a specific model
    """
    primary_path = MODEL_PATHS.get(model_key)

    if primary_path and primary_path.exists():
        return str(primary_path)
    else:
        raise FileNotFoundError(f"Model file not found for {model_key}. Checked path: {primary_path}")

def get_tokenizer_type():
    """
    Get the configured tokenizer type
    """
    return "bpe" if TOKENIZER_CONFIG["use_bpe"] else "dynamic"

def set_tokenizer_type(tokenizer_type):
    """
    Set the tokenizer type to use
    """
    if tokenizer_type not in ["dynamic", "bpe"]:
        raise ValueError(f"Invalid tokenizer type: {tokenizer_type}. Must be 'dynamic' or 'bpe'")
    
    TOKENIZER_CONFIG["use_bpe"] = (tokenizer_type == "bpe")

def get_vocab_size():
    """
    Get the configured vocab size
    """
    return TOKENIZER_CONFIG["default_vocab_size"]

def get_device():
    """
    Get the configured device
    """
    return AGENT_CONFIG["device"]

def get_rl_algorithm() -> RLAlgorithm:
    """
    Get the configured RL algorithm
    """
    return AGENT_CONFIG["algorithm"]

def get_embeddings_model_type() -> EmbeddingsModelType:
    """Get the configured expression embedder (TRAE or GNNAE)."""
    return AGENT_CONFIG["embeddings_model_type"]

def set_embeddings_model_type(embedder_type: Union[str, EmbeddingsModelType]):
    if isinstance(embedder_type, str):
        low = embedder_type.lower().strip()
        if low in ("gnn", "gnn_autoencoder"):
            AGENT_CONFIG["embeddings_model_type"] = EmbeddingsModelType.GNN_AUTOENCODER
        elif low in ("trae", "transformer_autoencoder"):
            AGENT_CONFIG["embeddings_model_type"] = EmbeddingsModelType.TRANSFORMER_AUTOENCODER
        else:
            raise ValueError(f"Unknown embedder type: {embedder_type}. Expected 'gnn' or 'trae'.")
    else:
        AGENT_CONFIG["embeddings_model_type"] = embedder_type

def _resolve_class(dotted_path: str):
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def get_env_class():
    """Resolve the Gym environment class from COMPONENT_CONFIG['env_class']."""
    return _resolve_class(COMPONENT_CONFIG["env_class"])

def get_policy_class():
    """Resolve the policy class from COMPONENT_CONFIG['policy_class']."""
    return _resolve_class(COMPONENT_CONFIG["policy_class"])

def get_wrapper_class():
    """Resolve the VecEnv wrapper from COMPONENT_CONFIG['wrapper_class'].

    Returns the sentinel string "auto", None, or the resolved class.
    """
    value = COMPONENT_CONFIG.get("wrapper_class", "auto")
    if value is None or value == "auto":
        return value
    return _resolve_class(value)

def print_config():
    """
    Print the current configuration
    """
    print("=== FHE RL Agent Configuration ===")
    print(f"Framework: {get_framework()}")
    print(f"Tokenizer type: {get_tokenizer_type()}")
    print(f"Default vocab size: {get_vocab_size()}")
    print(f"Device: {get_device()}")
    print(f"RL Algorithm: {get_rl_algorithm().value}")
    print(f"Embeddings model: {get_embeddings_model_type().value}")
    print(f"Env class: {COMPONENT_CONFIG['env_class']}")
    print(f"Policy class: {COMPONENT_CONFIG['policy_class']}")
    print(f"Wrapper class: {COMPONENT_CONFIG['wrapper_class']}")
    print("\nModel paths:")
    for key, path in MODEL_PATHS.items():
        status = "✓" if path.exists() else "✗"
        print(f"  {key}: {status} {path}")

