# -*- coding: utf-8 -*-
"""P2 数据管线。

    schema.py  格式的序列化 / 反序列化 / 校验
    io.py      流式读写 + 分片

规范见 docs/format_spec.md，计划见 docs/P2计划与规范.md。
"""
from mechgen.p2.schema import (
    FORMAT_VERSION, STATUSES, DELTA_KINDS, SchemaError,
    atom_to_list, list_to_atom,
    graph_to_dict, dict_to_graph,
    delta_to_dict, dict_to_delta,
    make_record, record_to_parts, validate_record, expect_of,
)
from mechgen.p2.io import (
    DEFAULT_SHARD_SIZE, SPLITS,
    ChainWriter, read_shard, read_split, iter_all, scan, list_shards,
)

__all__ = [
    "FORMAT_VERSION", "STATUSES", "DELTA_KINDS", "SchemaError",
    "atom_to_list", "list_to_atom",
    "graph_to_dict", "dict_to_graph",
    "delta_to_dict", "dict_to_delta",
    "make_record", "record_to_parts", "validate_record", "expect_of",
    "DEFAULT_SHARD_SIZE", "SPLITS",
    "ChainWriter", "read_shard", "read_split", "iter_all", "scan",
    "list_shards",
]
