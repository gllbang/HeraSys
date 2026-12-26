from enum import Enum


class EngineType(str, Enum):
    """Engine pools a DAG node can be dispatched to."""

    INPUT = "input"
    OUTPUT = "output"
    EMBEDDER = "embedder"
    VECTOR_DB = "vector_db"
    RERANKER = "reranker"
    LLM = "llm"
    AGGREGATOR = "aggregator"
    DUMMY = "dummy"

    @classmethod
    def list(cls) -> list:
        return list(cls)

    @classmethod
    def validate(cls, engine_type: str) -> bool:
        return engine_type in cls.__members__.values()
