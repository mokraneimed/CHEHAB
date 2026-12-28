import sys
import argparse
import os

PYTRS_FRAMEWORK = {
    "constrained": "constrained",
    "morl": "morl",
    "unified": "constrained",   # unified reuses the constrained pytrs config
    "baseline": "baseline",
}

framework_parser = argparse.ArgumentParser(add_help=False)
framework_parser.add_argument("--framework", choices=["constrained", "morl", "unified", "baseline"], default="constrained", help='Framework to use (default: constrained)')
args, _ = framework_parser.parse_known_args()
try:
    import pytrs.config
    pytrs.config.framework = PYTRS_FRAMEWORK.get(args.framework, "constrained")
except ImportError:
    pass

from .run import run_agent
from .train import train_agent
from .train_mo import train_agent_mo
from .test import test_agent, test_agent_v2
from .utils import load_embeddings_from_config
from .TRAE_bpe import BPETokenizer  # Import for pickle compatibility
from .morl import run_interactive, add_subparser
from .config import (
    get_model_path, get_tokenizer_type, 
    print_config, set_framework, 
    get_framework_spec, set_embeddings_model_type
)
from .baseline.run_baseline import run_agent as run_agent_baseline
from .run import run_agent_unified
from .unified_bisection import run_unified_bisection

def parse_arguments(args=None):
    """Parse command line arguments"""
    global framework_parser
    parser = argparse.ArgumentParser(description="FHE RL Agent", parents=[framework_parser])
    
    # Add tokenizer type argument
    parser.add_argument(
        '--tokenizer_type', 
        choices=['dynamic', 'bpe'], 
        default=get_tokenizer_type(),
        help='Tokenizer type to use (default: from config)'
    )

    parser.add_argument(
    '--embedder', type=str, choices=['gnn', 'trae'], default='gnn',
    help="Embedder: 'gnn' (Graph2Seq GNN AE, default for unified/constrained) or 'trae'"
    )
    
    # Add config flag
    parser.add_argument(
        '--show_config', 
        action='store_true',
        help='Show current configuration and exit'
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='mode', help='Available commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the agent')
    train_parser.add_argument(
        '--budgets',
        type=str,
        default=None,
        help='Comma-separated list of noise budgets (e.g., "300,400,500,1000,9000000")'
    )
    train_parser.add_argument(
        '--timesteps',
        type=int,
        default=2_000_000,
        help='Total training timesteps (default: 2000000)'
    )
    train_parser.add_argument(
        '--dataset',
        type=str,
        default="./fhe_rl/datasets/final_llm_dataset.txt",
        help='Path to the dataset file'
    )
    train_parser.add_argument(
        '--eval_freq',
        type=int,
        default=10000,
        help='Evaluation frequency (default: 10000)'
    )
    train_parser.add_argument(
        '--num_envs',
        type=int,
        default=8,
        help='Number of parallel environments (default: 8)'
    )
    train_parser.add_argument(
        '--denom_factor',
        type=int,
        default=4,
        help='Lagrangian update frequency denominator (default: 4, lower=more frequent updates)'
    )
    train_parser.add_argument('--method', type=str, default=None,
        choices=['none', 'lagrangian_od_ov', 'lagrangian_perstep', 'lagrangian_always_done',
                'margin_barrier', 'noise_masking', 'nato_sc', 'lagrangian_pid', 'lagrangian_pid_nato'],
        help='Constraint method (default: nato_sc for unified, lagrangian_od_ov otherwise)')
    train_parser.add_argument('--algo', type=str, default=None,
        choices=['ppo', 'focops', 'lagrangian_pid'],
        help='RL algorithm (default: lagrangian_pid for unified, ppo otherwise)')
    train_parser.add_argument('--budget_encoding', type=str, default=None,
        choices=['raw', 'embed', 'film'],
        help='Budget encoding (default: film for unified, raw otherwise)')

    train_parser.add_argument('--constraint', type=str, default='mem', choices=['mem', 'noise'],
    help="Constraint metric: 'mem' (peak RAM in MB) or 'noise'")

    train_parser.add_argument('--n_steps', type=int, default=2048,
    help='Rollout steps per env (default: 2048)')

    train_parser.add_argument('--policy_variant', type=str, default='film_a',
    choices=['film_a', 'film_b'], help='FiLM variant: film_a (budget) or film_b (budget + preference)')

    train_parser.add_argument('--checkpoint', type=str, default=None,
    help='Checkpoint .zip to resume from')

    train_parser.add_argument('--fresh_start', action='store_true', default=False,
    help='Ignore existing checkpoints and start from step 0')

    train_parser.add_argument('--eval_benchmarks', type=str, default=None,
    help="0-based line indices of benchmarks to evaluate on (e.g. '14')")   

    train_parser.add_argument('--eval_prefs', type=str, default=None,
    help="Eval preferences as 'w_ops,w_keys;...'")

    train_parser.add_argument('--n_pref', type=int, default=11,
    help='Number of preference points (default: 11)')

    train_parser.add_argument('--rules-subset', '--rules_subset', type=str,
    choices=['all', 'ops', 'rotations'], default='all',
    help="Rule subset: 'all' (joint), 'ops' (stage 1), 'rotations' (stage 2)")    

    train_parser.add_argument(
        '--ent_coef',
        type=float,
        default=0.01,
        help='Entropy coefficient for exploration (default: 0.01)'
    )
    train_parser.add_argument(
        '--curriculum',
        action='store_true',
        default=False,
        help='Enable curriculum budget scheduling (tight budgets first, then widen)'
    )
    
    # MORL training arguments
    train_parser.add_argument(
        '--n_cycle', type=int, default=1,
        help='Number of preference cycles (MORL)'
    )
    train_parser.add_argument(
        '--n_budget', type=int, default=5,
        help='Number of budget bins (MORL)'
    )
    train_parser.add_argument(
        '--lambda_env', type=float, default=0.0,
        help='Lambda for environment reward (MORL)'
    )
    train_parser.add_argument(
        '--lambda_kl', type=float, default=0.0,
        help='Lambda for KL penalty (MORL)'
    )
    train_parser.add_argument(
        '--mo_objective2', type=str, default='keys',
        choices=['keys', 'memory'],
        help='Second MORL objective: unique rotation keys or CKKS peak memory (default: keys)'
    )
    train_parser.add_argument(
        '--mem_backend', type=str, default='gpu',
        choices=['gpu', 'cpu'],
        help='Backend for memory estimator: gpu (HEonGPU) or cpu (Lattigo) (default: gpu)'
    )
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test the agent')
    test_parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to trained model .zip file (e.g., model_14007517_lagrangian_od_ov.zip)'
    )
    test_parser.add_argument(
        '--budgets',
        type=str,
        default=None,
        help='Comma-separated budgets to TEST on (e.g., "240,300,1000000")'
    )
    test_parser.add_argument(
        '--train_budgets',
        type=str,
        default=None,
        help='Comma-separated budgets the model was TRAINED on (for correct obs space). Defaults to --budgets.'
    )
    test_parser.add_argument(
        '--method',
        type=str,
        default='lagrangian_od_ov',
        choices=['none', 'lagrangian_od_ov', 'lagrangian_perstep', 'lagrangian_always_done', 'margin_barrier', 'noise_masking', 'nato_sc'],
        help='Constraint method the model was trained with (default: lagrangian_od_ov)'
    )
    test_parser.add_argument(
        '--test_mode',
        type=str,
        default='v1',
        choices=['v1', 'v2'],
        help='v1=existing test, v2=trajectory checkpointing + safety rollback'
    )
    test_parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output Excel file path (default: auto-generated from model name)'
    )
    test_parser.add_argument(
        '--benchmark',
        type=str,
        default=None,
        help='Path to benchmark expressions file (default: ./fhe_rl/datasets/benchmarks.txt)'
    )
    test_parser.add_argument(
        '--save_optimized',
        type=str,
        default=None,
        help='Save RL-optimized expressions to this file (one per line, expr:name format)'
    )
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run the agent')
    run_parser.add_argument('input_expr_file', help='Input expression file')
    run_parser.add_argument('output_vector_file', help='Output vector file')
    run_parser.add_argument('--w_ops', type=float, default=0.5, help='Weight for execution time (operations). Must be between 0 and 1.')
    run_parser.add_argument('--budget', type=int, default=None,
        help='Constraint budget for this run (unified only; default 9000000)')
    run_parser.add_argument('--staged', action='store_true', default=False,
        help='Use the staged pipeline: Stage 1 (ops) then Stage 2 (rotations) (unified only)')

    bis_parser = subparsers.add_parser('bisection',
        help='Coarse grid + bisection + Pareto front on the unified agent')
    bis_parser.add_argument('--model', type=str, required=True)
    bis_parser.add_argument('--benchmarks', type=str, default='./fhe_rl/datasets/benchmarks.txt')
    bis_parser.add_argument('--budgets', type=str, required=True)
    bis_parser.add_argument('--train_budgets', type=str, default=None)
    bis_parser.add_argument('--constraint', type=str, default='noise', choices=['mem', 'noise'])
    bis_parser.add_argument('--method', type=str, default='nato_sc')
    bis_parser.add_argument('--w_lo', type=float, default=0.1)
    bis_parser.add_argument('--w_hi', type=float, default=1.0)
    bis_parser.add_argument('--max_depth', type=int, default=3)
    bis_parser.add_argument('--output', type=str, default=None)

    # Interactive command from MORL
    add_subparser(subparsers)
    
    return parser.parse_args(args)


def usage() -> None:
    print(
        "Usage:\n"
        "  python -m fhe_rl train [--tokenizer_type {dynamic,bpe}]\n"
        "  python -m fhe_rl test  [--tokenizer_type {dynamic,bpe}]\n"
        "  python -m fhe_rl run   [--tokenizer_type {dynamic,bpe}] "
        "<input_expr_file> <output_vector_file>\n"
        "  python -m fhe_rl interactive [--mode {direct,menu}]   # Optimise FHE circuits interactively\n"
        "  python -m fhe_rl --show_config  # Show current configuration\n"
        "\n"
        "Options:\n"
        "  --tokenizer_type {dynamic,bpe}  Choose tokenizer type (overrides config)\n"
        "  --show_config                   Show current configuration\n"
        "\n"
        "All model paths are loaded from config.py."
    )
    sys.exit(1)


def main(args=None):
    """Main function with configuration support"""
    parsed_args = parse_arguments(args)
    
    # Configure framework
    if parsed_args.framework == "morl":
        framework_name = "mo"
    elif parsed_args.framework == "baseline":
        framework_name = "baseline"
    else:
        framework_name = parsed_args.framework

    set_framework(framework_name)
    spec = get_framework_spec()

    if framework_name in ("unified", "constrained"):
        embedder_choice = parsed_args.embedder
    else:
        embedder_choice = "trae"   # mo and baseline keep the original embedder
    set_embeddings_model_type(embedder_choice)
    
    # Show configuration if requested
    if parsed_args.show_config:
        print_config()
        return
    
    mode = parsed_args.mode
    if not mode:
        usage()

    # ────────────────────────────── TRAIN ─────────────────────────────
    if mode == "train":
        embeddings, tokenizer = load_embeddings_from_config(
        parsed_args.tokenizer_type, embedder_type=embedder_choice)
        
        # Parse budget options if provided
        budget_options = None
        if parsed_args.budgets:
            budget_options = [int(b.strip()) for b in parsed_args.budgets.split(',')]
            print(f"Using custom budgets: {budget_options}")
        elif framework_name == "unified":
            budget_options = ([1500, 2000, 2600, 1_000_000] if parsed_args.constraint == "mem"
                            else [230, 236, 369, 9_000_000])
            print(f"Using default {parsed_args.constraint.upper()} budgets: {budget_options}")
        
        if framework_name == "mo":
            train_agent_mo(
                parsed_args.dataset,
                embeddings,
                total_timesteps=parsed_args.timesteps,
                num_envs=parsed_args.num_envs,
                ent_coef=parsed_args.ent_coef,
                n_cycle=parsed_args.n_cycle,
                n_budget=parsed_args.n_budget,
                lambda_env=parsed_args.lambda_env,
                lambda_kl=parsed_args.lambda_kl,
                eval_freq=parsed_args.eval_freq,
                objective2=parsed_args.mo_objective2,
                mem_backend=parsed_args.mem_backend,
            )
        else:
            if framework_name == "unified":
                method = parsed_args.method or "nato_sc"
                algo = parsed_args.algo or "lagrangian_pid"
                budget_encoding = parsed_args.budget_encoding or "film"
            else:
                method = parsed_args.method or "lagrangian_od_ov"
                algo = parsed_args.algo or "ppo"
                budget_encoding = parsed_args.budget_encoding or "raw"
            train_kwargs = dict(
                total_timesteps=parsed_args.timesteps,
                num_envs=parsed_args.num_envs,
                budget_options=budget_options,
                denom_factor=parsed_args.denom_factor,
                constraint_method=method,
                budget_encoding=budget_encoding,
                ent_coef=parsed_args.ent_coef,
                curriculum=parsed_args.curriculum,
                algo=algo,
            )
            if framework_name == "unified":
                train_kwargs.update(
                    constraint_metric=parsed_args.constraint,
                    n_cycle=parsed_args.n_cycle,
                    n_budget=parsed_args.n_budget,
                    lambda_env=parsed_args.lambda_env,
                    lambda_kl=parsed_args.lambda_kl,
                    policy_variant=parsed_args.policy_variant,
                    pref_mode=spec["pref_mode"],
                    eval_freq=parsed_args.eval_freq,
                    checkpoint_path=parsed_args.checkpoint,
                    fresh_start=parsed_args.fresh_start,
                    n_pref=parsed_args.n_pref,
                    n_steps=parsed_args.n_steps,
                    rules_subset=parsed_args.rules_subset,
                    eval_benchmarks=parsed_args.eval_benchmarks,
                    eval_prefs=parsed_args.eval_prefs,
                )                            
            train_agent(parsed_args.dataset, embeddings, **train_kwargs)

    # ─────────────────────────────── TEST ─────────────────────────────
    elif mode == "test":
        embeddings, tokenizer = load_embeddings_from_config(
        parsed_args.tokenizer_type, embedder_type=embedder_choice)

        # Model path: CLI arg or fallback to config
        if parsed_args.model:
            agent_zip = parsed_args.model
        else:
            agent_zip = get_model_path("agent_model")

        # Budgets to test on
        test_budgets = None
        if parsed_args.budgets:
            test_budgets = [int(b.strip()) for b in parsed_args.budgets.split(',')]
            print(f"Testing on budgets: {test_budgets}")

        # Budgets the model was trained on (for obs space)
        train_budgets = None
        if parsed_args.train_budgets:
            train_budgets = [int(b.strip()) for b in parsed_args.train_budgets.split(',')]
        elif test_budgets:
            train_budgets = test_budgets

        benchmark_file = parsed_args.benchmark or "./fhe_rl/datasets/benchmarks.txt"
        test_fn = test_agent_v2 if parsed_args.test_mode == "v2" else test_agent
        kwargs = dict(
            budget_options=train_budgets,
            test_budgets=test_budgets,
            constraint_method=parsed_args.method,
            output_file=parsed_args.output,
        )
        if parsed_args.test_mode == "v2" and parsed_args.save_optimized:
            kwargs["save_optimized"] = parsed_args.save_optimized
        test_fn(benchmark_file, embeddings, agent_zip, **kwargs)

    # ─────────────────────────────── RUN ──────────────────────────────
    elif mode == "run":
        input_file = parsed_args.input_expr_file
        output_file = parsed_args.output_vector_file
        embeddings, tokenizer = load_embeddings_from_config(
        parsed_args.tokenizer_type, embedder_type=embedder_choice)
        if framework_name == "mo":
            if parsed_args.w_ops is None:
                parsed_args.w_ops = 0.5
            if not (0.0 <= parsed_args.w_ops <= 1.0):
                print("Error: w_ops must be between 0 and 1.")
                sys.exit(1)
            parsed_args.w_keys = 1.0 - parsed_args.w_ops
            agent_zip = get_model_path("mo_agent_model")
            from .run_mo import run_agent_mo
            run_agent_mo(input_file, embeddings, agent_zip, output_file, w_ops=parsed_args.w_ops, w_keys=parsed_args.w_keys)
        elif framework_name == "baseline":
            agent_zip = get_model_path("agent_model")
            run_agent_baseline(input_file, embeddings, agent_zip, output_file)
        elif framework_name == "unified":
            w_ops = parsed_args.w_ops if parsed_args.w_ops is not None else 0.5
            w_ops = round(float(w_ops), 6)

            if parsed_args.staged:
                model_path = get_model_path("unified_stage1_ops_model")
                model_stage2 = get_model_path("unified_stage2_rotations_model")
                for p in (model_path, model_stage2):
                    if not os.path.exists(p):
                        print(f"Error: staged model not found: {p}")
                        sys.exit(1)
            else:
                model_path = get_model_path("unified_agent_model")
                model_stage2 = None

            budget = parsed_args.budget if parsed_args.budget is not None else 9_000_000
            train_budgets = [int(b) for b in
                            os.environ.get("FHE_RL_TRAIN_BUDGETS", "230,236,369,9000000").split(",")]
            run_agent_unified(
                input_file, embeddings, model_path, output_file,
                budget=budget,
                train_budgets=train_budgets,
                preference=[w_ops, round(1.0 - w_ops, 6)],
                constraint_metric=os.environ.get("FHE_RL_CONSTRAINT", "noise"),
                constraint_method=os.environ.get("FHE_RL_METHOD", "nato_sc"),
                log_file=os.environ.get("FHE_RL_RUN_LOG"),
                model_stage2_filepath=model_stage2,
                rollback=os.environ.get("FHE_RL_ROLLBACK", "1") != "0",
            )
        else:
            agent_zip = get_model_path("agent_model")
            budget = parsed_args.budget if parsed_args.budget is not None else 9_000_000
            run_agent(input_file, embeddings, agent_zip, output_file, noise_budget=budget)

    elif mode == "interactive":
        run_interactive(mode=getattr(parsed_args, "interactive_mode", None))

    elif mode == "bisection":
        if framework_name != "unified":
            print("The 'bisection' command needs --framework unified.")
            sys.exit(1)

        embeddings, tokenizer = load_embeddings_from_config(
            parsed_args.tokenizer_type, embedder_type=embedder_choice)
        test_budgets = [int(b.strip()) for b in parsed_args.budgets.split(",")]
        train_budgets = ([int(b.strip()) for b in parsed_args.train_budgets.split(",")]
                        if parsed_args.train_budgets else test_budgets)
        run_unified_bisection(
            parsed_args.benchmarks, embeddings, parsed_args.model,
            test_budgets=test_budgets, train_budgets=train_budgets,
            constraint_metric=parsed_args.constraint,
            constraint_method=parsed_args.method,
            w_lo=parsed_args.w_lo, w_hi=parsed_args.w_hi,
            max_depth=parsed_args.max_depth,
            output_file=parsed_args.output,
        )

    else:
        print("Invalid command. Use 'train', 'test', 'run' or 'interactive'.")
        usage()




if __name__ == "__main__":
    main()
