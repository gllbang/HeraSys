import json
from pathlib import Path

import pytest

from HeraSys import HeraConfig
from benchmarks.herasys import parser


def test_default_config_and_core_variants():
    base = HeraConfig()
    assert base.policy == "joint"
    assert base.fusion is True
    assert base.completed_reuse is True
    assert base.sub_decoding is True
    assert base.max_query_wait_s == 25.0
    for alias in ("HeraSys", "herasys", "default"):
        assert HeraConfig.variant(alias) == base
    assert HeraConfig.variant("ayo") == HeraConfig.variant("Ayo")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("no_fusion", {"fusion": False, "completed_reuse": False}),
        ("fcfs", {"policy": "fcfs", "sub_decoding": False, "adaptive_splitting": False}),
        ("srtf", {"policy": "srtf", "resource_skew": False}),
        ("no_adaptive", {"adaptive_batching": False, "adaptive_splitting": False}),
        (
            "ayo",
            {
                "policy": "fcfs",
                "fusion": False,
                "completed_reuse": False,
                "sub_decoding": True,
                "adaptive_splitting": False,
            },
        ),
        ("short_first", {"alpha": 2.0, "rho": 0.05}),
        ("throughput", {"gamma": 0.5, "max_batch_wait_s": 0.008}),
        ("tail_fairness", {"delta": 1.5, "rho": 0.40, "max_query_wait_s": 12.0}),
    ],
)
def test_variant_presets(name, expected):
    cfg = HeraConfig.variant(name)
    for field, value in expected.items():
        assert getattr(cfg, field) == value


def test_benchmark_cli_defaults_and_env_override(monkeypatch):
    monkeypatch.delenv("HERASYS_LLM_MODEL", raising=False)
    monkeypatch.delenv("HERASYS_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("HERASYS_RERANKER_MODEL", raising=False)
    args = parser().parse_args(["--output", "/tmp/out"])
    assert args.search_provider == "auto"
    assert args.llm_model == "meta-llama/Meta-Llama-3-8B"
    assert args.embedding_model == "BAAI/bge-large-en-v1.5"
    assert args.reranker_model == "BAAI/bge-reranker-large"

    monkeypatch.setenv("HERASYS_LLM_MODEL", "/models/custom-llama")
    args_env = parser().parse_args(["--output", "/tmp/out"])
    assert args_env.llm_model == "/models/custom-llama"


def test_benchmark_manifest_uses_portable_model_ids():
    manifest = json.loads(Path("experiments/benchmark_config.json").read_text())
    assert manifest["models"]["llm"] == "meta-llama/Meta-Llama-3-8B"
    assert manifest["models"]["embedding"] == "BAAI/bge-large-en-v1.5"
    assert manifest["models"]["reranker"] == "BAAI/bge-reranker-large"
    assert manifest["search_provider"] == "auto"


def test_setup_packages_match_herasys_package():
    from setuptools import find_packages

    packages = find_packages(include=["HeraSys", "HeraSys.*"])
    assert "HeraSys" in packages
    assert "HeraSys.engines" in packages
    assert "HeraSys.dags" in packages
