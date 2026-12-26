"""Long-running Ray cluster that keeps all engines loaded between benchmark runs."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from .backends import RayWorker

CLUSTER_STATE = Path(".runtime/resident_cluster.json")
NAMESPACE = "herasys_resident"


def _actor_specs(
    *,
    llm_model,
    embedding_model,
    reranker_model,
    llm_instances=2,
    model_instances=3,
    rerank_instances=4,
    vector_instances=3,
    aux_on_cpu=False,
    reranker_on_cpu=True,
    llm_gpu_share=0.76,
    aux_gpu_share=0.06,
    rerank_cpu_threads=24,
):
    specs = []
    for i in range(llm_instances):
        specs.append(
            (f"llm_{i}", "llm", llm_model, llm_gpu_share, 2, False, None)
        )
    embed_cpu = aux_on_cpu
    embed_gpu = 0.0 if embed_cpu else aux_gpu_share
    for i in range(model_instances):
        specs.append(
            (f"embed_{i}", "embedding", embedding_model, embed_gpu, 1, embed_cpu, None)
        )
    rr_cpu = aux_on_cpu or reranker_on_cpu
    rr_gpu = 0.0 if rr_cpu else aux_gpu_share
    for i in range(rerank_instances):
        specs.append(
            (
                f"rerank_{i}",
                "reranking",
                reranker_model,
                rr_gpu,
                1,
                rr_cpu,
                rerank_cpu_threads if rr_cpu else None,
            )
        )
    for i in range(vector_instances):
        specs.append((f"vector_{i}", "vector", None, 0.0, 1, False, None))
    specs.append(("agg_0", "aggregate", None, 0.0, 1, False, None))
    specs.append(("tool_0", "tool", None, 0.0, 1, False, None))
    return specs


def start_actors(
    *,
    address,
    llm_model,
    embedding_model,
    reranker_model,
    llm_instances=2,
    model_instances=3,
    rerank_instances=4,
    vector_instances=3,
    vector_backend="pgvector",
    gpu_memory_utilization=0.78,
    max_model_len=2048,
    max_batch_size=32,
    prefill_token_budget=4096,
    reranker_dtype="float32",
    reranker_max_length=128,
    aux_on_cpu=False,
    reranker_on_cpu=True,
    rerank_cpu_threads=24,
    llm_gpu_share=0.76,
    aux_gpu_share=0.06,
    state_path=CLUSTER_STATE,
):
    import ray

    from .gpu import GPUWorker
    from .postgres import PgVectorWorker

    ray.init(address=address, namespace=NAMESPACE, ignore_reinit_error=True)
    actor_cls = ray.remote(GPUWorker)
    pg_cls = ray.remote(PgVectorWorker)

    specs = _actor_specs(
        llm_model=llm_model,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        llm_instances=llm_instances,
        model_instances=model_instances,
        rerank_instances=rerank_instances,
        vector_instances=vector_instances,
        aux_on_cpu=aux_on_cpu,
        reranker_on_cpu=reranker_on_cpu,
        llm_gpu_share=llm_gpu_share,
        aux_gpu_share=aux_gpu_share,
        rerank_cpu_threads=rerank_cpu_threads,
    )

    for name, *_ in specs:
        try:
            old = ray.get_actor(name, namespace=NAMESPACE)
            ray.kill(old, no_restart=True)
        except ValueError:
            pass

    # Phase 1: Start LLM actors first so vLLM profiles clean GPU memory.
    manifest = []
    llm_handles = []
    for name, kind, model, gpu_share, cpus, force_cpu, cpu_threads in specs:
        if kind != "llm":
            continue
        actor = actor_cls.options(
            name=name,
            namespace=NAMESPACE,
            lifetime="detached",
            num_gpus=gpu_share,
            num_cpus=cpus,
        ).remote(
            kind,
            model,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_batch_size=max_batch_size,
            prefill_token_budget=prefill_token_budget,
            reranker_dtype=reranker_dtype,
            force_cpu=force_cpu,
        )
        llm_handles.append((name, actor))

    for name, actor in llm_handles:
        info = ray.get(actor.ready.remote())
        info["actor_name"] = name
        manifest.append(info)

    # Phase 2: Start auxiliary actors (embedder, reranker, vector, agg, tool).
    aux_handles = []
    for name, kind, model, gpu_share, cpus, force_cpu, cpu_threads in specs:
        if kind == "llm":
            continue
        if kind == "vector" and vector_backend == "pgvector":
            actor = pg_cls.options(
                name=name,
                namespace=NAMESPACE,
                lifetime="detached",
                num_cpus=cpus,
            ).remote(os.environ.get("HERASYS_PG_DSN"))
        else:
            actor = actor_cls.options(
                name=name,
                namespace=NAMESPACE,
                lifetime="detached",
                num_gpus=gpu_share,
                num_cpus=cpus,
                scheduling_strategy="SPREAD",
            ).remote(
                kind,
                model,
                max_model_len=max_model_len,
                max_batch_size=max_batch_size if kind == "llm" else 32,
                prefill_token_budget=prefill_token_budget,
                gpu_memory_utilization=gpu_memory_utilization,
                reranker_dtype=reranker_dtype,
                reranker_max_length=reranker_max_length,
                force_cpu=force_cpu,
                cpu_threads=cpu_threads,
            )
        aux_handles.append((name, actor))

    for name, actor in aux_handles:
        info = ray.get(actor.ready.remote())
        info["actor_name"] = name
        manifest.append(info)

    state = {
        "address": address,
        "namespace": NAMESPACE,
        "llm_model": llm_model,
        "embedding_model": embedding_model,
        "reranker_model": reranker_model,
        "llm_instances": llm_instances,
        "model_instances": model_instances,
        "rerank_instances": rerank_instances,
        "vector_instances": vector_instances,
        "vector_backend": vector_backend,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "reranker_dtype": reranker_dtype,
        "reranker_max_length": reranker_max_length,
        "aux_on_cpu": aux_on_cpu,
        "reranker_on_cpu": reranker_on_cpu,
        "rerank_cpu_threads": rerank_cpu_threads,
        "manifest": manifest,
    }
    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state, indent=2), flush=True)
    return state


async def connect_resident_pools(
    state_path=CLUSTER_STATE,
    *,
    llm_max_sessions=12,
    mixed_prefill_batches=True,
    reset=True,
):
    import ray

    from HeraSys.engines.engine_types import EngineType
    from .runtime import ResourcePool

    state = json.loads(Path(state_path).read_text())
    if not ray.is_initialized():
        ray.init(
            address=state["address"],
            namespace=state["namespace"],
            ignore_reinit_error=True,
            log_to_driver=False,
        )

    def get_group(prefix, count):
        return [
            ray.get_actor(f"{prefix}_{i}", namespace=state["namespace"])
            for i in range(count)
        ]

    llm_actors = get_group("llm", state["llm_instances"])
    embed_actors = get_group("embed", state["model_instances"])
    rerank_actors = get_group(
        "rerank", state.get("rerank_instances", state["model_instances"])
    )
    vector_actors = get_group("vector", state["vector_instances"])
    agg_actors = get_group("agg", 1)
    tool_actors = get_group("tool", 1)
    all_actors = (
        llm_actors
        + embed_actors
        + rerank_actors
        + vector_actors
        + agg_actors
        + tool_actors
    )

    if reset:
        readiness = await asyncio.gather(*(a.reset.remote() for a in all_actors))
    else:
        readiness = await asyncio.gather(*(a.ready.remote() for a in all_actors))

    pools = {
        EngineType.LLM: ResourcePool(
            [RayWorker(a, defer_releases=True) for a in llm_actors],
            max_batch_size=max(16, llm_max_sessions),
            supports_state_fork=True,
            max_sessions=llm_max_sessions,
            mixed_decode_batches=True,
            mixed_prefill_batches=mixed_prefill_batches,
            batch_by_port_names=False,
        ),
        EngineType.EMBEDDER: ResourcePool(
            [RayWorker(a) for a in embed_actors],
            max_batch_size=32,
            batch_by_port_names=False,
        ),
        EngineType.RERANKER: ResourcePool(
            [RayWorker(a) for a in rerank_actors],
            max_batch_size=1 if state.get("reranker_on_cpu") else 32,
            batch_by_port_names=False,
        ),
        EngineType.VECTOR_DB: ResourcePool(
            [RayWorker(a) for a in vector_actors],
            max_batch_size=32,
            batch_by_port_names=False,
        ),
        EngineType.AGGREGATOR: ResourcePool(
            [RayWorker(a) for a in agg_actors],
            max_batch_size=32,
            batch_by_port_names=False,
        ),
        EngineType.DUMMY: ResourcePool(
            [RayWorker(a) for a in tool_actors],
            max_batch_size=1,
            batch_by_port_names=False,
        ),
    }
    return pools, all_actors, readiness, state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--address", required=True)
    p.add_argument(
        "--llm-model",
        default=os.environ.get("HERASYS_LLM_MODEL", "meta-llama/Meta-Llama-3-8B"),
    )
    p.add_argument(
        "--embedding-model",
        default=os.environ.get("HERASYS_EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"),
    )
    p.add_argument(
        "--reranker-model",
        default=os.environ.get("HERASYS_RERANKER_MODEL", "BAAI/bge-reranker-large"),
    )
    p.add_argument("--llm-instances", type=int, default=2)
    p.add_argument("--model-instances", type=int, default=3)
    p.add_argument("--rerank-instances", type=int, default=4)
    p.add_argument("--vector-instances", type=int, default=3)
    p.add_argument("--vector-backend", default="pgvector")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.78)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-batch-size", type=int, default=32)
    p.add_argument("--prefill-token-budget", type=int, default=4096)
    p.add_argument("--reranker-dtype", default="float32")
    p.add_argument("--reranker-max-length", type=int, default=128)
    p.add_argument("--aux-on-cpu", action="store_true")
    p.add_argument("--reranker-on-cpu", action="store_true", default=True)
    p.add_argument("--rerank-cpu-threads", type=int, default=24)
    p.add_argument("--llm-gpu-share", type=float, default=0.76)
    p.add_argument("--aux-gpu-share", type=float, default=0.06)
    p.add_argument("--state-path", default=str(CLUSTER_STATE))
    args = p.parse_args()
    start_actors(**vars(args))


if __name__ == "__main__":
    main()
