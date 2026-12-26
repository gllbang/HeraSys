"""Event-driven HeraSys scheduler.

A physical task can have several logical owners. Dependencies point to the
representative task, so fused nodes are dispatched once. Backends execute
homogeneous batches and report service time separately from queueing time.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from collections import OrderedDict, defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Any

from HeraSys.dags.node_commons import NodeOps, NodeType

from . import policy
from .config import HeraConfig
from .semantics import digest, parameters, prefill_batch_key, signature


_UNSET = object()


def _snapshot_value(value):
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    if isinstance(value, list):
        return [_snapshot_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _snapshot_value(v) for k, v in value.items()}
    return deepcopy(value)


def _clone_node(node):
    cloned = copy(node)
    cloned.config = _snapshot_value(node.config)
    cloned.input_kwargs = _snapshot_value(node.input_kwargs)
    return cloned


@dataclass
class ResourcePool:
    workers: list
    max_batch_size: int = 8
    supports_state_fork: bool = False
    max_sessions: int | None = None
    mixed_decode_batches: bool = False
    mixed_prefill_batches: bool = False
    batch_by_port_names: bool = True

    def __post_init__(self):
        if not self.workers or self.max_batch_size < 1:
            raise ValueError("Resource pools need workers and a positive batch limit")
        if self.max_sessions is not None and self.max_sessions < 1:
            raise ValueError("max_sessions must be positive when provided")


@dataclass
class Task:
    id: int
    node: Any
    signature: str
    bindings: dict
    dependencies: set
    owners: dict = field(default_factory=dict)  # (query id, node name) -> contribution
    status: str = "pending"
    output: Any = None
    slot: Any = None
    ready_at: float = 0.0
    created_at: float = field(default_factory=time.perf_counter)
    cacheable: bool = False
    heavy: bool = False
    priority: float = 0.0
    resources_released: bool = False
    batch_key: str | None = None
    namespace: str = "default"
    signature_aliases: set = field(default_factory=set)
    value_signature: str | None = None
    value_checked_affinity: Any = _UNSET
    session_cache_key: str | None = None
    audit: dict | None = None
    audit_inputs: dict | None = None
    pipeline_units: list | None = None
    resource_share: float = 0.0
    expected_finish: float = 0.0


@dataclass
class QueryState:
    id: str
    future: Any
    mapping: dict
    predictions: dict
    sinks: list
    deadline: float
    started: float
    parents: dict = field(default_factory=dict)
    completed: set = field(default_factory=set)
    attained_s: float = 0.0
    affinities: dict = field(default_factory=dict)
    sessions: dict = field(default_factory=dict)
    reused: int = 0
    pruned: int = 0
    mean_prediction: float = 0.0
    total_pred_s: float = 0.0
    completed_pred_s: float = 0.0


class HeraSys:
    def __init__(self, pools, config=None, profiles=None, calibrate=False):
        self.pools = pools
        self.config = config or HeraConfig()
        self.profiles = profiles
        self.calibrate = calibrate
        self.tasks = {}
        self.queries = {}
        self.signatures = {}
        self.value_signatures = {}
        self.cache = OrderedDict()
        self.events = []
        self.query_records = []
        self.node_audits = []
        self.timings = defaultdict(float)
        self._ids = itertools.count()
        self._used_query_ids = set()
        self._busy = {engine: {} for engine in pools}
        self._executions = set()
        # Bind the scheduler wake event to the loop that receives the first
        # submission. Constructing it here breaks Python 3.9 callers that create
        # a runtime between separate asyncio.run() invocations.
        self._wake = None
        self._loop_task = None
        self._closed = False
        self.load = 0.0
        self.balance = 0.0
        self.remaining = {}
        self.pending_admissions = 0
        self._pending_ids = {}
        self._ready_ids = {}
        self._dependents = defaultdict(set)
        self._running_ids = set()
        self._session_task_ids = set()
        self._pipeline_unit_owners = set()
        self._retire_candidates = set()
        self._retire_dirty = False
        self._state_changed = True
        self._last_refresh = 0.0

    def _mark_completed(self, state, name):
        if name not in state.completed:
            state.completed.add(name)
            state.completed_pred_s += state.predictions.get(name, 0.0)

    def _sync_task_ready(self, task):
        if task.status != "pending":
            self._ready_ids.pop(task.id, None)
            return
        unmet = False
        for d in task.dependencies:
            dep = self.tasks.get(d)
            if dep is None or dep.status != "completed":
                self._dependents[d].add(task.id)
                unmet = True
        if not unmet:
            self._ready_ids[task.id] = None
        else:
            self._ready_ids.pop(task.id, None)

    def _register_task(self, task):
        self.tasks[task.id] = task
        if task.status == "pending":
            self._pending_ids[task.id] = None
            self._sync_task_ready(task)
        else:
            self._retire_candidates.add(task.id)
            self._retire_dirty = True
        pool = self.pools.get(task.node.engine_type)
        if pool is not None and pool.max_sessions:
            self._session_task_ids.add(task.id)
        self._state_changed = True

    def _mark_task_running(self, task):
        self._pending_ids.pop(task.id, None)
        self._ready_ids.pop(task.id, None)
        self._running_ids.add(task.id)

    def _mark_task_done(self, task):
        self._pending_ids.pop(task.id, None)
        self._ready_ids.pop(task.id, None)
        self._running_ids.discard(task.id)
        if task.status == "completed":
            for cid in self._dependents.pop(task.id, ()):
                child = self.tasks.get(cid)
                if child is not None and child.status == "pending":
                    if all(
                        self.tasks[d].status == "completed" for d in child.dependencies
                    ):
                        self._ready_ids[cid] = None
        self._retire_candidates.add(task.id)
        self._retire_dirty = True
        self._state_changed = True

    def _remove_task(self, task_id):
        self._pending_ids.pop(task_id, None)
        self._ready_ids.pop(task_id, None)
        self._dependents.pop(task_id, None)
        self._running_ids.discard(task_id)
        self._session_task_ids.discard(task_id)
        self._pipeline_unit_owners.discard(task_id)
        self._retire_candidates.discard(task_id)
        self.tasks.pop(task_id, None)

    def record(self, event, **fields):
        if self.config.trace:
            self.events.append(
                {"event": event, "time_s": time.perf_counter(), **fields}
            )

    def _can_reuse(self, node):
        if not self.config.fusion or node.config.get("_hera_reuse") is False:
            return False
        if node.op_type in {NodeOps.LLM_PREFILLING, NodeOps.LLM_PARTIAL_PREFILLING}:
            return (
                self.pools[node.engine_type].supports_state_fork
                and node.config.get("temperature", 0) == 0
            )
        if node.op_type == NodeOps.VECTORDB_INGESTION:
            return bool(node.config.get("_hera_immutable", False))
        if node.op_type in {
            NodeOps.LLM_DECODING,
            NodeOps.LLM_PARTIAL_DECODING,
            NodeOps.LLM_FULL_PREFILLING,
        }:
            return (
                node.config.get("_hera_deterministic", False)
                and self.pools[node.engine_type].supports_state_fork
            )
        return node.op_type in {
            NodeOps.EMBEDDING,
            NodeOps.VECTORDB_SEARCHING,
            NodeOps.RERANKING,
            NodeOps.AGGREGATOR,
        } or bool(node.config.get("_hera_reuse", False))

    def _cache_get(self, key):
        entry = self.cache.get(key)
        if entry is None:
            return None
        expires, output = entry
        if expires <= time.perf_counter():
            del self.cache[key]
            return None
        self.cache.move_to_end(key)
        return _snapshot_value(output)

    def _propagate_session_key(self, task):
        if (
            task.session_cache_key is not None
            or task.node.op_type
            not in {NodeOps.LLM_DECODING, NodeOps.LLM_PARTIAL_DECODING}
            or not task.node.config.get("_hera_deterministic", False)
        ):
            return
        for binding in task.bindings.values():
            if binding[0] == "node":
                parent = self.tasks.get(binding[1])
                if parent is not None and parent.session_cache_key:
                    task.session_cache_key = parent.session_cache_key
                    return

    def _cache_put(self, task):
        if (
            not task.cacheable
            or not self.config.completed_reuse
            or not self.config.cache_entries
        ):
            return
        if any(isinstance(v, dict) and "state_key" in v for v in task.output.values()):
            return
        if (
            task.session_cache_key
            and task.node.config.get("final")
            and task.node.op_type
            in {NodeOps.LLM_DECODING, NodeOps.LLM_PARTIAL_DECODING}
        ):
            out_val = next(iter(task.output.values()), None)
            if isinstance(out_val, str):
                sess_entry = (
                    time.perf_counter() + self.config.cache_ttl_s,
                    {
                        "model": task.node.config.get("model"),
                        "text": out_val,
                        "audit": _snapshot_value(task.audit)
                        if task.audit is not None
                        else None,
                    },
                )
                self.cache[task.session_cache_key] = sess_entry
                self.cache.move_to_end(task.session_cache_key)
        entry = (
            time.perf_counter() + self.config.cache_ttl_s,
            _snapshot_value(task.output),
        )
        keys = [task.value_signature] if task.value_signature else []
        keys += sorted(task.signature_aliases - {task.signature})
        # Preserve admission-time suffix pruning even with a one-entry cache.
        keys.append(task.signature)
        for key in keys:
            self.cache[key] = entry
            self.cache.move_to_end(key)
        while len(self.cache) > self.config.cache_entries:
            self.cache.popitem(last=False)

    def submit(
        self,
        dag,
        inputs=None,
        *,
        query_id=None,
        namespace="default",
        timeout=300,
        submitted_at=None,
    ):
        """Submit a HeraSys DAG; return an asyncio Future of the sink output mapping.

        Namespace must identify the tenant/corpus/model revision whose results can
        safely be shared. The graph and input data are snapshotted at submission.
        """
        if self._closed:
            raise RuntimeError("HeraSys is closed")
        admission_started = time.perf_counter()
        arrival = time.perf_counter() if submitted_at is None else submitted_at
        loop = asyncio.get_running_loop()
        if self._wake is None:
            self._wake = asyncio.Event()
        query_id = query_id or f"q{next(self._ids)}"
        if query_id in self._used_query_ids:
            raise ValueError(f"Duplicate query id {query_id}")
        if timeout <= 0:
            raise ValueError("Query timeout must be positive")
        supplied = _snapshot_value(dag.query_inputs if inputs is None else inputs)
        topo = dag.topological_sort()
        compute = [n for n in topo if n.node_type == NodeType.COMPUTE]
        if not compute:
            raise ValueError("DAG contains no compute nodes")
        for node in compute:
            if node.engine_type not in self.pools:
                raise ValueError(f"No resource pool for {node.engine_type}")
        # Validate every binding before mutating scheduler state.
        plans, sigs, predictions, descendants, depths = {}, {}, {}, {}, {}
        for node in reversed(compute):
            children = [c for c in node.children if c.node_type == NodeType.COMPUTE]
            # Virtual input/output nodes do not count toward reverse depth.
            depths[node.name] = max((depths[c.name] + 1 for c in children), default=0)
            descendants[node.name] = set(children)
            if self.config.contribution_scope == "transitive":
                for child in children:
                    descendants[node.name].update(descendants[child.name])
            predictions[node.name] = (
                self.profiles.predict(node)
                if self.profiles
                else max(float(node.relative_ms or 1.0) / 1000, 1e-6)
            )
        for node in compute:
            bindings, semantic_bindings = {}, {}
            for port in node.input_names:
                producers = [p for p in node.parents if port in p.output_names]
                if len(producers) > 1:
                    raise ValueError(
                        f"Ambiguous input {node.name}.{port}; use distinct ports"
                    )
                if producers and producers[0].node_type == NodeType.COMPUTE:
                    parent = producers[0]
                    bindings[port] = ("node", parent.name, port)
                    semantic_bindings[port] = {
                        "producer": sigs[parent.name],
                        "port": port,
                    }
                else:
                    input_values = producers[0].input_values if producers else {}
                    if port in supplied:
                        value = supplied[port]
                    elif port in input_values:
                        value = input_values[port]
                    elif node.input_kwargs.get(port) is not None:
                        value = node.input_kwargs[port]
                    else:
                        raise ValueError(f"Missing input {node.name}.{port}")
                    bindings[port] = ("value", _snapshot_value(value))
                    semantic_bindings[port] = {"value": value}
            parents = [p.name for p in node.parents if p.node_type == NodeType.COMPUTE]
            reuse = self._can_reuse(node)
            sig = signature(
                node, semantic_bindings, [sigs[p] for p in parents], namespace
            )
            if not reuse:
                sig = digest([sig, query_id, node.name])
            sigs[node.name] = sig
            phi = sum(
                self.config.omega_work * predictions[u.name]
                + self.config.omega_depth * depths[u.name]
                for u in descendants[node.name]
            )
            phi += self.config.omega_branch * len(descendants[node.name])
            plans[node.name] = (_clone_node(node), bindings, parents, reuse, phi)

        mapping = {}
        state = QueryState(
            query_id,
            loop.create_future(),
            mapping,
            predictions,
            [
                n.name
                for n in compute
                if not any(c.node_type == NodeType.COMPUTE for c in n.children)
            ],
            arrival + timeout,
            arrival,
        )
        state.sessions = {
            name: node.config.get("_hera_session") for name, (node, *_) in plans.items()
        }
        state.parents = {name: list(plan[2]) for name, plan in plans.items()}
        state.total_pred_s = sum(predictions.values())
        state.mean_prediction = state.total_pred_s / max(1, len(predictions))
        self.queries[query_id] = state
        self._used_query_ids.add(query_id)
        for name, (node, bindings, parents, reuse, phi) in plans.items():
            sig = sigs[name]
            # Decode signatures express semantic equality, but the corresponding
            # prefill may have been executed independently on another actor.
            # Reuse completed answers here; fuse live decodes only after actual
            # KV identity and actor affinity are known in _fuse_ready_values.
            is_decode = node.op_type in {
                NodeOps.LLM_DECODING,
                NodeOps.LLM_PARTIAL_DECODING,
            }
            existing_id = self.signatures.get(sig) if reuse and not is_decode else None
            task = self.tasks.get(existing_id)
            if task is not None and task.status in {"pending", "running"}:
                state.reused += 1
                self.record(
                    "fusion" if task.status == "pending" else "inflight_reuse",
                    query_id=query_id,
                    node=name,
                    representative=task.id,
                )
            else:
                task_id = next(self._ids)
                physical_bindings = {
                    port: (
                        ("node", mapping[binding[1]], binding[2])
                        if binding[0] == "node"
                        else binding
                    )
                    for port, binding in bindings.items()
                }
                task = Task(
                    task_id,
                    node,
                    sig,
                    physical_bindings,
                    {mapping[p] for p in parents},
                    namespace=namespace,
                    signature_aliases={sig},
                )
                # Backend state handles cannot outlive their owning engine session.
                task.cacheable = reuse and node.op_type not in {
                    NodeOps.LLM_PREFILLING,
                    NodeOps.LLM_PARTIAL_PREFILLING,
                }
                if is_decode and not node.config.get("final"):
                    task.cacheable = False
                cached = (
                    self._cache_get(sig)
                    if task.cacheable and self.config.completed_reuse
                    else None
                )
                if cached is not None:
                    task.status, task.output = "completed", cached
                    task.dependencies.clear()
                    state.reused += 1
                    self.record("cache_hit", query_id=query_id, node=name)
                self._register_task(task)
                if reuse:
                    self.signatures[sig] = task.id
            task.owners[(query_id, name)] = phi
            mapping[name] = task.id
            if task.status == "completed":
                self._mark_completed(state, name)
        # A cached suffix needs no recomputation of ancestors that serve only it.
        required = set()
        frontier = list(state.sinks)
        while frontier:
            name = frontier.pop()
            if name in required:
                continue
            required.add(name)
            if self.tasks[mapping[name]].status != "completed":
                frontier.extend(plans[name][2])
        for name in set(mapping) - required:
            tid = mapping[name]
            self.tasks[tid].owners.pop((query_id, name), None)
            self._retire_candidates.add(tid)
            self._retire_dirty = True
            self._mark_completed(state, name)
            state.pruned += 1
        for name in required:
            task = self.tasks[mapping[name]]
            if task.pipeline_units is not None:
                self._attach_pipeline_owner(task, query_id, name)
        self.record(
            "query_arrival",
            query_id=query_id,
            logical_nodes=len(mapping),
            reused_nodes=state.reused,
            namespace=namespace,
        )
        def _on_query_done(_):
            self._retire_dirty = True
            self._state_changed = True
            self._wake.set()

        state.future.add_done_callback(_on_query_done)
        self._state_changed = True
        self._wake.set()
        if self._loop_task is None:
            self._loop_task = loop.create_task(self._run())
        self.timings["admission_s"] += time.perf_counter() - admission_started
        return state.future

    async def run_query(self, query):
        """Run a DAG query object and return its sink outputs."""
        return await self.submit(
            query.DAG,
            query.query_inputs,
            query_id=query.query_id,
            namespace=query.context.get("namespace", "default"),
            timeout=query.timeout,
        )

    async def submit_factory(self, factory, **options):
        """Choose graph granularity after observing the actual arrival window.

        The factory receives current load and returns (DAG, inputs). Queueing and
        construction remain inside the request's original latency/deadline.
        """
        options.setdefault("submitted_at", time.perf_counter())
        self.pending_admissions += 1
        try:
            await asyncio.sleep(self.config.fusion_window_s)
            load = policy.load_factor(
                len(self.queries) + self.pending_admissions,
                0,
                sum(len(pool.workers) for pool in self.pools.values()),
                self.config,
            )
            dag, inputs = factory(load)
        finally:
            self.pending_admissions -= 1
        return await self.submit(dag, inputs, **options)

    def _inputs(self, task):
        values = {}
        for port, binding in task.bindings.items():
            if binding[0] == "value":
                values[port] = binding[1]
            else:
                values[port] = self.tasks[binding[1]].output[binding[2]]
        return values

    def _attach_pipeline_owner(self, task, query_id, original_name):
        """Attach a late duplicate to every still-needed unit of a shared pipeline."""
        state = self.queries[query_id]
        original_parents = list(state.parents[original_name])
        names = {
            unit["suffix"]: f"{original_name}::{unit['suffix']}"
            for unit in task.pipeline_units
        }
        for unit in task.pipeline_units:
            name = names[unit["suffix"]]
            if name in state.mapping:
                raise ValueError(f"Reserved pipeline node name already exists: {name}")
            child = self.tasks[unit["task_id"]]
            state.mapping[name] = child.id
            state.predictions[name] = unit["prediction"]
            state.sessions[name] = None
            state.parents[name] = (
                [names[parent] for parent in unit["parents"]]
                if unit["parents"]
                else original_parents
            )
            child.owners[(query_id, name)] = 0.0
            if child.status == "completed":
                state.completed.add(name)
        state.parents[original_name] = [
            names[unit["suffix"]] for unit in task.pipeline_units if unit["last"]
        ]
        state.predictions[original_name] = 0.000001
        state.total_pred_s = sum(state.predictions.values())
        state.completed_pred_s = sum(state.predictions[n] for n in state.completed)
        state.mean_prediction = state.total_pred_s / max(1, len(state.predictions))
        self._recompute_contributions(state)

    def _recompute_contributions(self, state):
        children = {name: set() for name in state.mapping}
        for name, parents in state.parents.items():
            for parent in parents:
                children[parent].add(name)
        depths, descendants = {}, {}

        def visit(name):
            if name in depths:
                return
            for child in children[name]:
                visit(child)
            depths[name] = max((depths[c] + 1 for c in children[name]), default=0)
            descendants[name] = set(children[name])
            if self.config.contribution_scope == "transitive":
                for child in children[name]:
                    descendants[name].update(descendants[child])

        for name in children:
            visit(name)
            task = self.tasks.get(state.mapping[name])
            if task is not None and (state.id, name) in task.owners:
                successors = descendants[name]
                task.owners[(state.id, name)] = sum(
                    self.config.omega_work * state.predictions[child]
                    + self.config.omega_depth * depths[child]
                    for child in successors
                ) + self.config.omega_branch * len(successors)

    def _expand_ready_pipelines(self, ready):
        from HeraSys.engines.engine_types import EngineType

        from .pipeline import partitions
        from .workflows import primitive

        changed = False
        for task in ready:
            spec = task.node.config.get("pipeline")
            if spec is None:
                continue
            try:
                inputs = self._inputs(task)
                size = len(inputs[spec["split_ports"][0]])
                count = policy.split_factor(self.load, max(1, size), self.config)
                if task.heavy and self.config.adaptive_splitting:
                    count = max(count, self.config.min_heavy_splits)
                pieces = partitions(spec, inputs, count)
                # Validate all engines and owner names before changing graph state.
                for stage in spec["stages"]:
                    if EngineType(stage["engine"]) not in self.pools:
                        raise ValueError(
                            f"No pipeline resource pool for {stage['engine']}"
                        )
                for q, original in task.owners:
                    if any(
                        name.startswith(original + "::pipeline:")
                        for name in self.queries[q].mapping
                    ):
                        raise ValueError("Pipeline internal names collide with the DAG")
                units, last_units = [], []
                for lane, piece in enumerate(pieces if size else []):
                    values = {port: ("value", value) for port, value in piece.items()}
                    row_count = len(piece[spec["split_ports"][0]])
                    previous, previous_suffix = None, None
                    for step, stage in enumerate(spec["stages"]):
                        suffix = f"pipeline:{lane}:{step}"
                        node = primitive(
                            f"{task.node.name}::{suffix}",
                            NodeOps(stage["op"]),
                            EngineType(stage["engine"]),
                            stage["inputs"],
                            stage["outputs"],
                            ms=stage["relative_ms"] * row_count / size,
                            **{**stage["config"], "_hera_rows": row_count},
                        )
                        bindings = {port: values[port] for port in node.input_names}
                        semantic = {
                            port: {"value": binding[1]}
                            if binding[0] == "value"
                            else {
                                "producer": self.tasks[binding[1]].signature,
                                "port": binding[2],
                            }
                            for port, binding in bindings.items()
                        }
                        parents = [previous] if previous is not None else []
                        sig = signature(
                            node,
                            semantic,
                            [self.tasks[p].signature for p in parents],
                            task.namespace,
                        )
                        reuse = self._can_reuse(node)
                        if not reuse:
                            sig = digest([sig, task.id, suffix])
                        child = (
                            self.tasks.get(self.signatures.get(sig)) if reuse else None
                        )
                        if child is None or child.status == "failed":
                            child = Task(
                                next(self._ids),
                                node,
                                sig,
                                bindings,
                                set(parents),
                                cacheable=reuse,
                                namespace=task.namespace,
                                signature_aliases={sig},
                            )
                            cached = (
                                self._cache_get(sig)
                                if reuse and self.config.completed_reuse
                                else None
                            )
                            if cached is not None:
                                child.status, child.output = "completed", cached
                                child.dependencies.clear()
                            self._register_task(child)
                            if reuse:
                                self.signatures[sig] = child.id
                        prediction = (
                            self.profiles.predict(node)
                            if self.profiles
                            else node.relative_ms / 1000
                        )
                        units.append(
                            {
                                "suffix": suffix,
                                "task_id": child.id,
                                "prediction": prediction,
                                "parents": [previous_suffix] if previous_suffix else [],
                                "last": step == len(spec["stages"]) - 1,
                            }
                        )
                        for port in node.output_names:
                            values[port] = ("node", child.id, port)
                        previous, previous_suffix = child.id, suffix
                    last_units.append(previous)
                gather_ports = {
                    port: [f"{port}__lane_{lane}" for lane in range(len(last_units))]
                    for port in task.node.output_names
                }
                task.bindings = {
                    f"{port}__lane_{lane}": ("node", child_id, port)
                    for lane, child_id in enumerate(last_units)
                    for port in task.node.output_names
                }
                task.dependencies = set(last_units)
                task.node = primitive(
                    task.node.name,
                    NodeOps.AGGREGATOR,
                    task.node.engine_type,
                    list(task.bindings),
                    task.node.output_names,
                    ms=0.001,
                    mode="pipeline_gather",
                    gather_ports=gather_ports,
                )
                task.batch_key = None
                task.ready_at = 0.0
                task.pipeline_units = units
                self._pipeline_unit_owners.add(task.id)
                self._sync_task_ready(task)
                self._state_changed = True
                for q, original in list(task.owners):
                    self._attach_pipeline_owner(task, q, original)
                self.record(
                    "pipeline_split",
                    task_id=task.id,
                    owners=[list(owner) for owner in task.owners],
                    rows=size,
                    splits=len(pieces) if size else 0,
                    stages=len(spec["stages"]),
                    unit_ids=[unit["task_id"] for unit in units],
                    load=self.load,
                )
                changed = True
            except Exception as exc:
                task.status = "failed"
                self._mark_task_done(task)
                for q, _ in task.owners:
                    future = self.queries[q].future
                    if not future.done():
                        future.set_exception(exc)
                self.record("pipeline_error", task_id=task.id, error=str(exc))
                changed = True
        return changed

    def _affinity(self, task):
        slots = set()
        for q, name in task.owners:
            state = self.queries[q]
            session = state.sessions[name]
            if session in state.affinities:
                slots.add(state.affinities[session])
        if len(slots) > 1:
            raise RuntimeError(
                "A fused stateful task has conflicting engine affinities"
            )
        return next(iter(slots), None)

    def _refresh(self):
        estimates = {}
        dyn = self.config.dynamic_remaining
        eps = self.config.epsilon
        for q, s in self.queries.items():
            if s.future.done():
                continue
            if len(s.completed) >= len(s.predictions):
                estimates[q] = 0.0
            else:
                todo = max(0.0, s.total_pred_s - s.completed_pred_s)
                if not dyn:
                    estimates[q] = s.total_pred_s if todo > 0.0 else 0.0
                else:
                    done = s.completed_pred_s
                    correction = (
                        max(1.0, s.attained_s / (done + eps)) if done > 0.0 else 1.0
                    )
                    estimates[q] = correction * todo
        now = time.perf_counter()
        self._last_refresh = now
        projected = {
            q: (now - self.queries[q].started) + est
            for q, est in estimates.items()
        }
        longs = policy.long_queries(projected, self.config.eta)
        ready = []
        for tid in list(self._ready_ids):
            task = self.tasks.get(tid)
            if task is None or task.status != "pending":
                self._ready_ids.pop(tid, None)
                continue
            if not task.owners:
                continue
            owners = [(q, n) for q, n in task.owners if q in estimates]
            if not owners:
                continue
            if not task.ready_at:
                task.ready_at = now
            is_compute_heavy_op = task.node.op_type in {
                NodeOps.LLM_PREFILLING,
                NodeOps.LLM_PARTIAL_PREFILLING,
                NodeOps.LLM_FULL_PREFILLING,
                NodeOps.LLM_DECODING,
                NodeOps.LLM_PARTIAL_DECODING,
                NodeOps.RERANKING,
            }
            task.heavy = any(
                q in longs
                and (
                    is_compute_heavy_op
                    or self.queries[q].predictions[n] >= self.queries[q].mean_prediction
                )
                for q, n in owners
            )
            # Sum logical contributions from active owners on the unfused DAG.
            phi = sum(task.owners[o] for o in owners)
            sq = min(estimates[q] for q, _ in owners)
            task.priority = policy.priority(sq, phi, task.heavy, self.config)
            ready.append(task)
        self.load = policy.load_factor(
            len(estimates),
            len(ready),
            sum(len(p.workers) for p in self.pools.values()),
            self.config,
        )
        from .allocation import balancing_weight

        self.remaining = estimates
        self.balance = balancing_weight(
            self.load,
            [now - self.queries[q].started + value for q, value in estimates.items()],
            self.config,
        )
        if self.config.audit_nodes or len(estimates) <= 16:
            self.record(
                "schedule",
                load=self.load,
                balance=self.balance,
                active=len(estimates),
                ready=len(ready),
                long_queries=sorted(longs),
                remaining_s=estimates,
            )
        return ready

    def _fuse_ready_values(self, ready):
        """Fuse ready tasks that receive identical runtime input values."""
        if not self.config.fusion or not self.config.value_fusion:
            return ready, False
        changed = False
        eligible = {
            NodeOps.RERANKING,
            NodeOps.LLM_PREFILLING,
            NodeOps.VECTORDB_SEARCHING,
            NodeOps.LLM_PARTIAL_DECODING,
            NodeOps.LLM_DECODING,
        }
        for task in ready:
            if task.id not in self.tasks or task.node.op_type not in eligible:
                continue
            if not self._can_reuse(task.node):
                continue
            affinity = self._affinity(task)
            if (
                task.value_signature is not None
                and task.value_checked_affinity == affinity
                and self.value_signatures.get(task.value_signature) == task.id
            ):
                continue
            if task.value_signature is None or task.value_checked_affinity != affinity:
                task.value_signature = digest(
                    {
                        "ready_values": True,
                        "namespace": task.namespace,
                        "op": task.node.op_type,
                        "engine": task.node.engine_type,
                        "parameters": parameters(task.node.config),
                        # Engine-local KV handle names can collide across actors.
                        "affinity": affinity,
                        "inputs": self._inputs(task),
                        "outputs": list(task.node.io_schema.output_format),
                    }
                )
                task.value_checked_affinity = affinity
            key = task.value_signature
            existing = self.tasks.get(self.value_signatures.get(key))
            if (
                existing is not None
                and existing.id != task.id
                and existing.status in {"pending", "running"}
            ):
                left, right = affinity, self._affinity(existing)
                if left is not None and right is not None and left != right:
                    continue
                # Redirect every consumer and logical owner to one physical task.
                owner_task_ids = {
                    tid
                    for q, _ in task.owners
                    for tid in self.queries[q].mapping.values()
                }
                for tid in owner_task_ids:
                    child = self.tasks.get(tid)
                    if child is None:
                        continue
                    for unit in child.pipeline_units or []:
                        if unit["task_id"] == task.id:
                            unit["task_id"] = existing.id
                    if task.id in child.dependencies:
                        child.dependencies.remove(task.id)
                        child.dependencies.add(existing.id)
                        self._sync_task_ready(child)
                    for port, binding in child.bindings.items():
                        if binding[0] == "node" and binding[1] == task.id:
                            child.bindings[port] = ("node", existing.id, binding[2])
                for (query_id, name), phi in task.owners.items():
                    state = self.queries[query_id]
                    state.mapping[name] = existing.id
                    state.reused += 1
                    session = state.sessions[name]
                    if session and existing.slot is not None:
                        state.affinities[session] = existing.slot
                    existing.owners[(query_id, name)] = phi
                    self.record(
                        "value_fusion",
                        query_id=query_id,
                        node=name,
                        representative=existing.id,
                    )
                existing.signature_aliases.update(task.signature_aliases)
                for alias in task.signature_aliases:
                    self.signatures[alias] = existing.id
                self._remove_task(task.id)
                self._state_changed = True
                changed = True
                continue
            if existing is not None and existing.id == task.id:
                continue
            if (
                self.config.completed_reuse
                and task.node.op_type == NodeOps.LLM_PREFILLING
                and task.node.config.get("temperature", 0) == 0
                and task.node.output_names
            ):
                skey = digest(
                    ["session_result", key, task.node.config.get("max_tokens")]
                )
                task.session_cache_key = skey
                deps = [
                    self.tasks[cid]
                    for cid in self._dependents.get(task.id, ())
                    if cid in self.tasks
                ]
                if deps and all(
                    d.node.op_type
                    in {NodeOps.LLM_DECODING, NodeOps.LLM_PARTIAL_DECODING}
                    and d.node.config.get("_hera_deterministic", False)
                    for d in deps
                ):
                    cached_sess = self._cache_get(skey)
                    if (
                        isinstance(cached_sess, dict)
                        and cached_sess.get("model") == task.node.config.get("model")
                        and isinstance(cached_sess.get("text"), str)
                    ):
                        task.output = {
                            task.node.output_names[0]: {
                                "_hera_finished": True,
                                "_hera_cached_session": True,
                                "model": cached_sess["model"],
                                "text": cached_sess["text"],
                            }
                        }
                        task.status = "completed"
                        if self.config.audit_nodes:
                            task.audit = cached_sess.get("audit")
                        self._mark_task_done(task)
                        for query_id, name in task.owners:
                            state = self.queries[query_id]
                            self._mark_completed(state, name)
                            state.reused += 1
                            self.record(
                                "value_cache_hit", query_id=query_id, node=name
                            )
                        self._wake.set()
                        changed = True
                        continue
            cached = (
                self._cache_get(key)
                if task.cacheable and self.config.completed_reuse
                else None
            )
            if cached is not None:
                task.output, task.status = cached, "completed"
                self._mark_task_done(task)
                for query_id, name in task.owners:
                    state = self.queries[query_id]
                    self._mark_completed(state, name)
                    state.reused += 1
                    self.record("value_cache_hit", query_id=query_id, node=name)
                self._cache_put(task)
                self._wake.set()
                changed = True
            else:
                self.value_signatures[key] = task.id
        return [
            task for task in ready if task.id in self.tasks and task.status == "pending"
        ], changed

    def _finish_terminal_decodes(self, ready):
        changed = False
        for task in ready:
            if task.node.op_type not in {
                NodeOps.LLM_DECODING,
                NodeOps.LLM_PARTIAL_DECODING,
            }:
                continue
            handle = next(iter(self._inputs(task).values()))
            if not isinstance(handle, dict) or handle.get("_hera_finished") is not True:
                continue
            model = task.node.config.get("model")
            if model and model != handle.get("model"):
                continue
            task.output = {
                task.node.output_names[0]: handle["text"]
                if task.node.config.get("final")
                else handle
            }
            task.status, task.slot = "completed", self._affinity(task)
            self._mark_task_done(task)
            if self.config.audit_nodes:
                source = next(
                    (
                        self.tasks[b[1]]
                        for b in task.bindings.values()
                        if b[0] == "node"
                    ),
                    None,
                )
                task.audit = source.audit if source is not None else None
            for query_id, name in task.owners:
                state = self.queries[query_id]
                self._mark_completed(state, name)
                if handle.get("_hera_cached_session") is True:
                    state.reused += 1
                else:
                    state.pruned += 1
            self._propagate_session_key(task)
            self._cache_put(task)
            self.record(
                "terminal_decode",
                task_id=task.id,
                node=task.node.name,
                owners=[list(owner) for owner in task.owners],
                service_s=0.0,
                elapsed_s=0.0,
            )
            changed = True
        if changed:
            self._wake.set()
        return [task for task in ready if task.status == "pending"], changed

    def _batch_key(self, task):
        if task.batch_key is None:
            if (
                self.pools[task.node.engine_type].mixed_prefill_batches
                and task.node.op_type == NodeOps.LLM_PREFILLING
            ):
                task.batch_key = prefill_batch_key(task.node.config)
                return task.batch_key
            if self.pools[
                task.node.engine_type
            ].mixed_decode_batches and task.node.op_type in {
                NodeOps.LLM_DECODING,
                NodeOps.LLM_PARTIAL_DECODING,
            }:
                # GPUWorker tracks each sequence's token target and final-output
                # conversion independently. Port names and final flags are not
                # CUDA compatibility constraints for a decode step.
                task.batch_key = digest(["decode", task.node.config.get("model")])
                return task.batch_key
            task.batch_key = digest(
                [
                    task.node.op_type,
                    parameters(task.node.config),
                    list(task.node.io_schema.input_format)
                    if self.pools[task.node.engine_type].batch_by_port_names
                    else len(task.node.io_schema.input_format),
                    list(task.node.io_schema.output_format)
                    if self.pools[task.node.engine_type].batch_by_port_names
                    else len(task.node.io_schema.output_format),
                ]
            )
        return task.batch_key

    def _active_sessions(self, engine, slot):
        sessions = set()
        for tid in list(self._session_task_ids):
            task = self.tasks.get(tid)
            if task is None:
                self._session_task_ids.discard(tid)
                continue
            if task.node.engine_type != engine:
                continue
            holds_state = (
                task.status == "completed"
                and not task.resources_released
                and isinstance(task.output, dict)
                and any(
                    isinstance(value, dict) and "state_key" in value
                    for value in task.output.values()
                )
            )
            if task.status not in {"pending", "running"} and not holds_state:
                if task.resources_released or task.status == "failed":
                    self._session_task_ids.discard(tid)
                continue
            for q, name in task.owners:
                session = self.queries[q].sessions[name]
                if session and self.queries[q].affinities.get(session) == slot:
                    sessions.add((q, session))
        return len(sessions)

    def _age_key(self, task, now):
        if self.config.max_query_wait_s is not None:
            arrived = min(self.queries[q].started for q, _ in task.owners)
            if now - arrived >= self.config.max_query_wait_s:
                return (arrived, task.created_at, task.id)
        if self.config.max_ready_wait_s is not None:
            if now - task.ready_at >= self.config.max_ready_wait_s:
                return (task.ready_at, task.created_at, task.id)
        return None

    def _dispatch(self, ready):
        if (
            self.config.joint_allocation
            and self.config.adaptive_batching
            and self.profiles is not None
            and not self.calibrate
        ):
            return self._dispatch_joint(ready)
        return self._dispatch_greedy(ready)

    def _dispatch_joint(self, ready):
        from .allocation import choose_allocation, session_continuations

        now, next_wake = time.perf_counter(), None
        continuations = session_continuations(
            self.tasks,
            self.queries,
            ready
            + [
                t
                for workers in self._busy.values()
                for batch in workers.values()
                for t in batch
            ],
        )
        by_engine = defaultdict(list)
        for task in ready:
            by_engine[task.node.engine_type].append(task)
        for engine, pool in self.pools.items():
            busy = self._busy[engine]
            candidates = by_engine.get(engine)
            if not candidates:
                continue
            candidates = sorted(
                candidates,
                key=lambda task: (-task.priority, task.created_at, task.id),
            )
            for slot, worker in enumerate(pool.workers):
                if slot in busy:
                    continue
                sessions = (
                    self._active_sessions(engine, slot) if pool.max_sessions else 0
                )

                def limit(task):
                    if (
                        pool.max_sessions
                        and task.node.op_type == NodeOps.LLM_PREFILLING
                    ):
                        return min(pool.max_batch_size, pool.max_sessions - sessions)
                    return pool.max_batch_size

                available = [
                    t
                    for t in candidates
                    if self._affinity(t) in {None, slot} and limit(t) > 0
                ]
                if not available:
                    continue
                age_keys = {
                    t.id: key
                    for t in available
                    if (key := self._age_key(t, now)) is not None
                }
                heavy_share = sum(
                    t.resource_share
                    for batch in busy.values()
                    for t in batch
                    if t.heavy
                )
                reservation = (
                    min(
                        1.0, max(0.0, self.config.rho * len(pool.workers) - heavy_share)
                    )
                    if self.config.resource_skew
                    and any(t.heavy for t in available)
                    and not age_keys
                    else 0.0
                )
                groups = defaultdict(list)
                for task in candidates:
                    groups[self._batch_key(task)].append(task)
                for group in groups.values():
                    if age_keys:
                        group.sort(
                            key=lambda t: (
                                (0, age_keys[t.id])
                                if t.id in age_keys
                                else (1, (-t.priority, t.created_at, t.id))
                            )
                        )
                    elif reservation:
                        group.sort(key=lambda t: not t.heavy)
                eligible = set()
                ids = {t.id for t in available}
                oldest = min(age_keys, key=age_keys.get) if age_keys else None
                for group in groups.values():
                    feasible = [t for t in group if t.id in ids]
                    if not feasible or (
                        oldest is not None and feasible[0].id != oldest
                    ):
                        continue
                    head = feasible[0]
                    window = max(
                        self.config.max_batch_wait_s * self.balance,
                        self.config.fusion_window_s if self.config.fusion else 0,
                    )
                    delay = head.ready_at + window - now
                    if len(feasible) < limit(head) and delay > 0:
                        next_wake = (
                            delay if next_wake is None else min(next_wake, delay)
                        )
                        continue
                    eligible.update(t.id for t in feasible)
                # Do not block other classes on an unexpired heavy batching window.
                required = (
                    reservation
                    if any(t.heavy and t.id in eligible for t in available)
                    else 0.0
                )
                # Pick the highest-priority ready class first, then search batch sizes within it.
                heads = [
                    next((t for t in group if t.id in eligible), None)
                    for group in groups.values()
                ]
                heads = [
                    t for t in heads if t is not None and (not required or t.heavy)
                ]
                if not heads:
                    continue
                head = max(heads, key=lambda t: (t.priority, -t.id))
                eligible.intersection_update(
                    t.id for t in groups[self._batch_key(head)]
                )
                allocation = choose_allocation(
                    list(groups.values()),
                    slot=slot,
                    capacity=len(pool.workers),
                    max_batch_size=pool.max_batch_size,
                    profiles=self.profiles,
                    queries=self.queries,
                    remaining=self.remaining,
                    now=now,
                    balance=self.balance,
                    busy=busy,
                    affinity=self._affinity,
                    reservation=required,
                    config=self.config,
                    eligible=eligible,
                    limit=limit,
                    continuations=continuations,
                )
                if allocation is None:
                    continue
                batch = allocation.tasks
                busy[slot] = batch
                for task, share in zip(batch, allocation.shares):
                    candidates.remove(task)
                    task.status, task.slot = "running", slot
                    self._mark_task_running(task)
                    task.resource_share = share
                    task.expected_finish = now + allocation.duration_s
                    for q, name in task.owners:
                        session = self.queries[q].sessions[name]
                        if session:
                            self.queries[q].affinities[session] = slot
                self.record(
                    "dispatch",
                    engine=str(engine),
                    slot=slot,
                    task_ids=[t.id for t in batch],
                    nodes=[t.node.name for t in batch],
                    batch_size=len(batch),
                    priorities=[t.priority for t in batch],
                    contributions=[sum(t.owners.values()) for t in batch],
                    heavy=[t.heavy for t in batch],
                    reserved=bool(required),
                    aging_override=bool(age_keys),
                    ready_wait_s=[now - t.ready_at for t in batch],
                    load=self.load,
                    balance=self.balance,
                    resource_shares=allocation.shares,
                    allocation_grid="equal_batch_engine_shares",
                    predicted_batch_s=allocation.duration_s,
                    allocation_objective_s=allocation.objective_s,
                    allocation_penalty_s=allocation.penalty_s,
                )
                execution = asyncio.create_task(
                    self._execute(engine, slot, worker, batch)
                )
                self._executions.add(execution)
                execution.add_done_callback(self._executions.discard)
        return next_wake

    def _feeds_underfed_engine(self, task, by_engine):
        src_engine = task.node.engine_type
        cur_id = task.id
        seen = {cur_id}
        for _ in range(16):
            deps = self._dependents.get(cur_id)
            if not deps:
                return False
            next_id = None
            for cid in deps:
                child = self.tasks.get(cid)
                if child is None or child.status != "pending":
                    continue
                eng = child.node.engine_type
                if eng != src_engine:
                    pool = self.pools.get(eng)
                    if pool is None:
                        return False
                    n_workers = len(pool.workers)
                    return (
                        len(self._busy[eng]) < n_workers
                        or len(by_engine.get(eng, ())) < n_workers
                    )
                if next_id is None and cid not in seen:
                    next_id = cid
            if next_id is None:
                return False
            seen.add(next_id)
            cur_id = next_id
        return False

    def _dispatch_greedy(self, ready):
        next_wake = None
        now = time.perf_counter()
        by_engine = defaultdict(list)
        for t in ready:
            by_engine[t.node.engine_type].append(t)
        for engine, pool in self.pools.items():
            busy = self._busy[engine]
            candidates = by_engine.get(engine)
            if not candidates:
                continue
            if self.config.policy == "fcfs":
                candidates = sorted(
                    candidates, key=lambda t: (t.ready_at, t.created_at, t.id)
                )
            else:
                candidates = sorted(
                    candidates, key=lambda t: (-t.priority, t.created_at, t.id)
                )
            reservation = policy.reserved_slots(len(pool.workers), self.config)
            for slot, worker in enumerate(pool.workers):
                if slot in busy:
                    continue
                available = [t for t in candidates if self._affinity(t) in {None, slot}]
                sessions = (
                    self._active_sessions(engine, slot) if pool.max_sessions else 0
                )
                if pool.max_sessions and sessions >= pool.max_sessions:
                    available = [
                        t for t in available if t.node.op_type != NodeOps.LLM_PREFILLING
                    ]
                if not available:
                    continue
                heavy_share = sum(
                    t.resource_share
                    for batch in busy.values()
                    for t in batch
                    if t.heavy
                )
                heavy = [t for t in available if t.heavy]
                reserve = bool(
                    self.config.resource_skew
                    and self.config.rho > 0
                    and heavy
                    and heavy_share < self.config.rho * len(pool.workers)
                )
                if reserve:
                    heavy.sort(
                        key=lambda t: (
                            min(self.queries[q].started for q, _ in t.owners),
                            -t.priority,
                            t.id,
                        )
                    )
                head = heavy[0] if reserve else available[0]
                age_keys = {
                    t.id: key
                    for t in available
                    if (key := self._age_key(t, now)) is not None
                }
                if age_keys:
                    # Optional hard priority floor: oldest feasible ready
                    # task wins even when mean+std labels no active query as long.
                    # Apply the floor to every batch position; otherwise new,
                    # high-priority tasks can consume all but the first slot.
                    available.sort(
                        key=lambda t: (
                            (0, age_keys[t.id])
                            if t.id in age_keys
                            else (1, (-t.priority, t.created_at, t.id))
                        )
                    )
                    head = available[0]
                    # Once the floor is active, all feasible aged tasks precede
                    # the heavy-node preference, including the rest of a batch.
                    reserve = False
                feeder_ids = set()
                if pool.max_sessions and self.config.policy == "joint":
                    feeders = [
                        t
                        for t in available
                        if self._feeds_underfed_engine(t, by_engine)
                    ]
                    if feeders:
                        feeder_ids = {t.id for t in feeders}
                        head = feeders[0]
                        reserve = False
                if (
                    pool.max_sessions
                    and sessions > 0
                    and self.config.adaptive_batching
                    and head.id not in feeder_ids
                ):
                    free_slots = pool.max_sessions - sessions
                    if head.node.op_type == NodeOps.LLM_PREFILLING and free_slots == 1:
                        ready_decodes = [
                            t
                            for t in available
                            if t.node.op_type
                            in {NodeOps.LLM_DECODING, NodeOps.LLM_PARTIAL_DECODING}
                        ]
                        if len(ready_decodes) >= 2:
                            head = ready_decodes[0]
                    elif (
                        head.node.op_type
                        in {NodeOps.LLM_DECODING, NodeOps.LLM_PARTIAL_DECODING}
                        and free_slots >= 2
                        and not reserve
                    ):
                        ready_prefills = [
                            t
                            for t in available
                            if t.node.op_type == NodeOps.LLM_PREFILLING
                        ]
                        if ready_prefills:
                            head = ready_prefills[0]
                key = self._batch_key(head)
                compatible = [head] + [
                    t for t in available if t is not head and self._batch_key(t) == key
                ]
                if feeder_ids:
                    compatible.sort(
                        key=lambda t: (t.id not in feeder_ids, -t.priority, t.id)
                    )
                elif reserve:
                    # Serve ready heavy nodes first, then lend otherwise idle
                    # batch positions to compatible normal nodes.
                    compatible.sort(
                        key=lambda t: (
                            not t.heavy,
                            min(self.queries[q].started for q, _ in t.owners)
                            if t.heavy
                            else 0.0,
                            -t.priority,
                        )
                    )
                # Never renew a batching deadline: prevents starvation at sparse arrivals.
                wait = (
                    self.config.max_batch_wait_s * self.load
                    if self.config.adaptive_batching
                    and pool.max_batch_size > 1
                    and len(compatible) == 1
                    and head.node.op_type != NodeOps.AGGREGATOR
                    else 0
                )
                is_decode = head.node.op_type in {
                    NodeOps.LLM_DECODING,
                    NodeOps.LLM_PARTIAL_DECODING,
                }
                window = max(
                    wait,
                    self.config.fusion_window_s
                    if self.config.fusion and not is_decode
                    else 0,
                )
                limit = pool.max_batch_size
                if pool.max_sessions and head.node.op_type == NodeOps.LLM_PREFILLING:
                    limit = min(limit, max(1, pool.max_sessions - sessions))
                elif not pool.max_sessions and len(compatible) > 1:
                    idle_slots = len(pool.workers) - len(busy)
                    if idle_slots > 1:
                        limit = min(limit, math.ceil(len(compatible) / idle_slots))
                deadline = head.ready_at + window
                if len(compatible) < limit and now < deadline:
                    delay = deadline - now
                    next_wake = delay if next_wake is None else min(next_wake, delay)
                    continue
                candidates_for_batch = compatible[:limit]
                chosen = (
                    policy.batch_size(candidates_for_batch, self.profiles, self.load)
                    if self.config.adaptive_batching
                    else len(candidates_for_batch)
                )

                batch = candidates_for_batch[:chosen]
                share = 1.0 / len(batch)
                busy[slot] = batch
                for task in batch:
                    candidates.remove(task)
                    task.status, task.slot = "running", slot
                    self._mark_task_running(task)
                    task.resource_share = share
                    for q, name in task.owners:
                        session = self.queries[q].sessions[name]
                        if session:
                            self.queries[q].affinities[session] = slot
                self.record(
                    "dispatch",
                    engine=str(engine),
                    slot=slot,
                    task_ids=[t.id for t in batch],
                    nodes=[t.node.name for t in batch],
                    batch_size=len(batch),
                    priorities=[t.priority for t in batch],
                    contributions=[sum(t.owners.values()) for t in batch],
                    heavy=[t.heavy for t in batch],
                    reserved=reserve,
                    aging_override=bool(age_keys),
                    ready_wait_s=[now - t.ready_at for t in batch],
                    load=self.load,
                    resource_shares=[share] * len(batch),
                )
                execution = asyncio.create_task(
                    self._execute(engine, slot, worker, batch)
                )
                self._executions.add(execution)
                execution.add_done_callback(self._executions.discard)
        return next_wake

    async def _execute(self, engine, slot, worker, batch):
        started = time.perf_counter()
        try:
            payload = [
                {
                    "task_id": t.id,
                    "op": t.node.op_type.value
                    if hasattr(t.node.op_type, "value")
                    else t.node.op_type,
                    "config": {**t.node.config, "_hera_audit": True}
                    if self.config.audit_nodes
                    else t.node.config,
                    "inputs": self._inputs(t),
                    "outputs": list(t.node.io_schema.output_format),
                }
                for t in batch
            ]
            self.timings["payload_s"] += time.perf_counter() - started
            if self.config.audit_nodes:
                for task, request in zip(batch, payload):
                    task.audit_inputs = {
                        port: digest(value)
                        for port, value in request["inputs"].items()
                        if not (isinstance(value, dict) and "state_key" in value)
                    }
            results = await worker.execute_batch(payload)
            postprocess_started = time.perf_counter()
            if len(results) != len(batch):
                raise RuntimeError("Backend returned wrong batch result count")
            for task, result in zip(batch, results):
                output = result["output"]
                required = set(task.node.io_schema.output_format)
                if not isinstance(output, dict) or not required.issubset(output):
                    raise RuntimeError(f"Invalid output schema for {task.node.name}")
                rows = task.node.config.get("_hera_rows")
                if rows is not None and any(
                    isinstance(output[port], (str, bytes, dict))
                    or not hasattr(output[port], "__len__")
                    or len(output[port]) != rows
                    for port in required
                ):
                    raise ValueError(
                        f"Pipeline stage changed its row axis: {task.node.name}"
                    )
                service_s = float(result["service_s"])
                if not math.isfinite(service_s) or service_s < 0:
                    raise ValueError(
                        "Backend service time must be finite and nonnegative"
                    )
            if self.profiles and self.calibrate:
                self.profiles.observe_batch(
                    [t.node for t in batch],
                    max(float(r["service_s"]) for r in results),
                    wall_s=postprocess_started - started,
                )
            for task, result in zip(batch, results):
                task.output, task.status = result["output"], "completed"
                self._mark_task_done(task)
                if self.config.audit_nodes:
                    task.audit = result.get("audit")
                service_s = float(result["service_s"])
                if self.profiles and self.calibrate:
                    self.profiles.observe(task.node, service_s)
                self._propagate_session_key(task)
                self._cache_put(task)
                for query_id, name in task.owners:
                    state = self.queries.get(query_id)
                    if state and name not in state.completed:
                        self._mark_completed(state, name)
                        state.attained_s += service_s
                        session = state.sessions[name]
                        if session:
                            state.affinities[session] = slot
                self.record(
                    "node_complete",
                    task_id=task.id,
                    node=task.node.name,
                    owners=[list(o) for o in task.owners],
                    service_s=service_s,
                    elapsed_s=time.perf_counter() - started,
                )
            self.timings["postprocess_s"] += time.perf_counter() - postprocess_started
        except Exception as exc:
            affected = {q for task in batch for q, _ in task.owners}
            for task in batch:
                task.status = "failed"
                self._mark_task_done(task)
            for q in affected:
                state = self.queries.get(q)
                if state and not state.future.done():
                    state.future.set_exception(exc)
            self.record(
                "batch_error",
                engine=str(engine),
                error=str(exc),
                queries=sorted(affected),
            )
        finally:
            self._busy[engine].pop(slot, None)
            self._state_changed = True
            self._wake.set()

    async def _retire(self):
        now = time.perf_counter()
        if not self._retire_dirty and not any(
            now >= s.deadline for s in self.queries.values()
        ):
            return
        self._retire_dirty = False
        for q, state in list(self.queries.items()):
            if not state.future.done() and now >= state.deadline:
                state.future.set_exception(
                    TimeoutError(f"Query {q} exceeded its deadline")
                )
            if not state.future.done() and len(state.completed) == len(state.mapping):
                output = {}
                for name in state.sinks:
                    for key, value in self.tasks[state.mapping[name]].output.items():
                        if key in output:
                            raise ValueError(
                                f"Duplicate sink output {key}; use distinct output names"
                            )
                        output[key] = _snapshot_value(value)
                state.future.set_result(output)
            if not state.future.done():
                continue
            failed = state.future.cancelled() or state.future.exception() is not None
            record = {
                "query_id": q,
                "latency_s": now - state.started,
                "status": "failed" if failed else "completed",
                "logical_nodes": sum(
                    1
                    for tid in state.mapping.values()
                    if tid not in self.tasks
                    or self.tasks[tid].pipeline_units is None
                ),
                "reused_nodes": state.reused,
                "pruned_nodes": state.pruned,
                "attained_service_s": state.attained_s,
            }
            if self.config.audit_nodes:
                nodes = {}
                for name, task_id in state.mapping.items():
                    task = self.tasks.get(task_id)
                    if task is None:
                        continue
                    has_handle = isinstance(task.output, dict) and any(
                        isinstance(v, dict) and "state_key" in v
                        for v in task.output.values()
                    )
                    nodes[name] = {
                        "op": task.node.op_type,
                        "status": task.status,
                        "input_sha256": task.audit_inputs,
                        "output_sha256": digest(task.audit["token_ids"])
                        if has_handle and task.audit
                        else None
                        if has_handle or task.output is None
                        else digest(task.output),
                        "llm": task.audit,
                    }
                self.node_audits.append({"query_id": q, "nodes": nodes})
            self.query_records.append(record)
            self.record("query_complete", **record)
            for name, task_id in state.mapping.items():
                if task_id in self.tasks:
                    self.tasks[task_id].owners.pop((q, name), None)
                    self._retire_candidates.add(task_id)
            del self.queries[q]
        if not self._retire_candidates:
            return
        # Outputs held by active queries stay alive; release engine KV handles explicitly.
        releases = {}
        needed = set()
        for tid in self._pending_ids:
            t = self.tasks[tid]
            if t.owners:
                needed.update(t.dependencies)
        for tid in self._running_ids:
            t = self.tasks[tid]
            if t.owners:
                needed.update(t.dependencies)
        for tid in list(self._pipeline_unit_owners):
            task = self.tasks.get(tid)
            if task is None:
                self._pipeline_unit_owners.discard(tid)
                continue
            if task.owners and task.pipeline_units:
                for unit in task.pipeline_units:
                    needed.add(unit["task_id"])
        for task_id in list(self._retire_candidates):
            task = self.tasks.get(task_id)
            if task is None:
                self._retire_candidates.discard(task_id)
                continue
            has_handle = isinstance(task.output, dict) and any(
                isinstance(v, dict) and "state_key" in v for v in task.output.values()
            )
            if has_handle and task_id not in needed and not task.resources_released:
                releases.setdefault((task.node.engine_type, task.slot), []).append(
                    task.output
                )
                task.resources_released = True
            if task.owners or task.status == "running" or task_id in needed:
                if (
                    task.owners
                    and task.status == "completed"
                    and (not has_handle or task.resources_released)
                ):
                    self._retire_candidates.discard(task_id)
                continue
            if (
                task.output is not None
                and task.slot is not None
                and not task.resources_released
            ):
                releases.setdefault((task.node.engine_type, task.slot), []).append(
                    task.output
                )
            for alias in task.signature_aliases or {task.signature}:
                if self.signatures.get(alias) == task_id:
                    del self.signatures[alias]
            if self.value_signatures.get(task.value_signature) == task_id:
                del self.value_signatures[task.value_signature]
            self._remove_task(task_id)
        if releases:
            await asyncio.gather(
                *(
                    self.pools[engine].workers[slot].release(outputs)
                    for (engine, slot), outputs in releases.items()
                    if hasattr(self.pools[engine].workers[slot], "release")
                )
            )

    async def _run(self):
        try:
            ready = []
            deadline = None
            timed_out = False
            while not self._closed:
                self._wake.clear()
                now = time.perf_counter()
                need_full = (
                    not timed_out
                    or self._state_changed
                    or self._retire_dirty
                    or (now - self._last_refresh >= 0.25)
                    or (deadline is not None and now >= deadline)
                )
                if need_full:
                    self._state_changed = False
                    phase_started = time.perf_counter()
                    await self._retire()
                    self.timings["retire_wall_s"] += time.perf_counter() - phase_started
                    phase_started = time.perf_counter()
                    ready = self._refresh()
                    self.timings["refresh_s"] += time.perf_counter() - phase_started
                    while True:
                        phase_started = time.perf_counter()
                        expanded = self._expand_ready_pipelines(ready)
                        self.timings["pipeline_expansion_s"] += (
                            time.perf_counter() - phase_started
                        )
                        if expanded:
                            phase_started = time.perf_counter()
                            ready = self._refresh()
                            self.timings["refresh_s"] += (
                                time.perf_counter() - phase_started
                            )
                            continue
                        phase_started = time.perf_counter()
                        ready, terminal_changed = self._finish_terminal_decodes(ready)
                        self.timings["terminal_decode_s"] += (
                            time.perf_counter() - phase_started
                        )
                        phase_started = time.perf_counter()
                        ready, changed = self._fuse_ready_values(ready)
                        self.timings["value_fusion_s"] += (
                            time.perf_counter() - phase_started
                        )
                        if not changed and not terminal_changed:
                            break
                        # Refresh contributions and cached successors before dispatching the fused graph.
                        phase_started = time.perf_counter()
                        ready = self._refresh()
                        self.timings["refresh_s"] += (
                            time.perf_counter() - phase_started
                        )
                    deadline = min(
                        (s.deadline for s in self.queries.values()), default=None
                    )
                else:
                    ready = [
                        t
                        for t in ready
                        if t.status == "pending" and t.id in self.tasks
                    ]
                phase_started = time.perf_counter()
                delay = self._dispatch(ready)
                self.timings["dispatch_s"] += time.perf_counter() - phase_started
                if deadline is not None:
                    timeout = max(0.001, deadline - time.perf_counter())
                    delay = timeout if delay is None else min(delay, timeout)
                timed_out = False
                try:
                    if delay is None:
                        await self._wake.wait()
                    else:
                        await asyncio.wait_for(self._wake.wait(), max(delay, 0.0001))
                except asyncio.TimeoutError:
                    timed_out = True
        except Exception as exc:
            self._closed = True
            for state in self.queries.values():
                if not state.future.done():
                    state.future.set_exception(exc)
            self.record("scheduler_error", error=str(exc))
            raise

    async def close(self):
        for state in self.queries.values():
            if not state.future.done():
                state.future.cancel()
        if self._executions:
            await asyncio.gather(*list(self._executions))
        self._retire_dirty = True
        await self._retire()
        self._closed = True
        self._wake.set()
        try:
            if self._loop_task:
                await self._loop_task
        finally:
            await asyncio.gather(
                *(
                    worker.flush_releases()
                    for pool in self.pools.values()
                    for worker in pool.workers
                    if hasattr(worker, "flush_releases")
                )
            )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
