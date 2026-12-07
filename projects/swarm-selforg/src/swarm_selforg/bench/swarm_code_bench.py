"""SwarmCodeBench: Parameterized multi-scale real-Python multi-agent coding benchmark (N=8..1024).

Each scenario tiles K independent, dependency-constrained 6-module Python microservice DAGs
across N decentralized agents with:
  - Strict local O(d) observations and zero global broadcast
  - Scarce specialized capabilities (only a small subset of agents hold `s2`, forcing
    real peer capability lending via `grant` to complete downstream integration modules)
  - 5% per-episode agent crashes (forcing lease recovery via `reclaim`)
  - Real Python code synthesis (Execution Plane, no `Action:` prefill) and live isolated
    unit-test execution on every completed DAG node
  - Compact tick-by-tick trace recording for visual self-organization replay at every N
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from swarm_selforg.core.types import AgentState, Task, TaskState
from swarm_selforg.gen.config import TaskGenConfig
from swarm_selforg.gen.generator import Scenario

SCALE_TO_SERVICES: dict[int, int] = {
    8: 1,      # 6 real Python modules
    16: 2,     # 12 real Python modules
    32: 4,     # 24 real Python modules
    64: 8,     # 48 real Python modules
    256: 24,   # 144 real Python modules
    512: 48,   # 288 real Python modules
    1024: 64,  # 384 real Python modules
}


@dataclass(frozen=True)
class CodeTaskSpec:
    task_id: str
    service_idx: int
    domain: str
    fn_name: str
    skill: str
    deps: tuple[str, ...]
    duration: int
    prompt: str
    test_code: str
    ref_code: str


def _make_etl_service(svc: int, tid_base: int) -> list[CodeTaskSpec]:
    """6-module analytics ETL microservice with unique parameterized thresholds."""
    p = f"s{svc}_"
    min_amt = float((svc % 5) * 2 + 1)  # 1.0, 3.0, 5.0, 7.0, 9.0
    k_def = (svc % 3) + 1               # 1, 2, or 3
    t0, t1, t2, t3, t4, t5 = [f"T{tid_base + i:03d}" for i in range(6)]
    return [
        CodeTaskSpec(
            task_id=t0,
            service_idx=svc,
            domain="etl",
            fn_name=f"{p}parse_csv",
            skill="s0",
            deps=(),
            duration=2,
            prompt=(
                f"Write a Python function `{p}parse_csv(lines: list[str]) -> list[dict[str, str]]`.\n"
                "The first non-empty line is the comma-separated header (strip whitespace around headers and values).\n"
                "Skip blank lines. Return a list of dicts mapping header -> value."
            ),
            test_code=(
                f"rows = {p}parse_csv(['id, cat, val', '1, a, 12.5', '', '2, b, 30'])\n"
                "assert rows == [{'id': '1', 'cat': 'a', 'val': '12.5'}, {'id': '2', 'cat': 'b', 'val': '30'}]"
            ),
            ref_code=(
                f"def {p}parse_csv(lines: list[str]) -> list[dict[str, str]]:\n"
                "    clean = [ln.strip() for ln in lines if ln.strip()]\n"
                "    if not clean:\n"
                "        return []\n"
                "    headers = [h.strip() for h in clean[0].split(',')]\n"
                "    return [dict(zip(headers, [v.strip() for v in ln.split(',')])) for ln in clean[1:]]\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t1,
            service_idx=svc,
            domain="etl",
            fn_name=f"{p}filter_rows",
            skill="s0",
            deps=(t0,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}filter_rows(rows: list[dict[str, str]]) -> list[dict]`.\n"
                f"Convert each row's `'val'` to float. Keep only rows where `'val'` is a valid float >= {min_amt}.\n"
                "Return new dicts with `'id'`, `'cat'`, and float `'val'`."
            ),
            test_code=(
                f"out = {p}filter_rows([\n"
                f"    {{'id': '1', 'cat': 'a', 'val': '{min_amt + 5.0}'}},\n"
                f"    {{'id': '2', 'cat': 'a', 'val': '{min_amt - 1.0}'}},\n"
                "    {'id': '3', 'cat': 'b', 'val': 'nan_str'},\n"
                "])\n"
                f"assert len(out) == 1 and out[0]['id'] == '1' and abs(out[0]['val'] - {min_amt + 5.0}) < 1e-6"
            ),
            ref_code=(
                f"def {p}filter_rows(rows: list[dict[str, str]]) -> list[dict]:\n"
                "    out = []\n"
                "    for r in rows:\n"
                "        try:\n"
                "            v = float(r['val'])\n"
                "        except (KeyError, ValueError, TypeError):\n"
                "            continue\n"
                f"        if v >= {min_amt}:\n"
                "            out.append({'id': r['id'], 'cat': r['cat'], 'val': v})\n"
                "    return out\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t2,
            service_idx=svc,
            domain="etl",
            fn_name=f"{p}agg_by_cat",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}agg_by_cat(rows: list[dict]) -> dict[str, dict[str, float]]`.\n"
                "Group rows by `'cat'` and return `{cat: {'count': int, 'sum': float, 'avg': float}}`."
            ),
            test_code=(
                f"s = {p}agg_by_cat([\n"
                "    {'id': '1', 'cat': 'x', 'val': 10.0},\n"
                "    {'id': '2', 'cat': 'x', 'val': 20.0},\n"
                "    {'id': '3', 'cat': 'y', 'val': 30.0},\n"
                "])\n"
                "assert s['x']['count'] == 2 and abs(s['x']['avg'] - 15.0) < 1e-6 and abs(s['y']['sum'] - 30.0) < 1e-6"
            ),
            ref_code=(
                f"def {p}agg_by_cat(rows: list[dict]) -> dict[str, dict[str, float]]:\n"
                "    b: dict[str, list[float]] = {}\n"
                "    for r in rows:\n"
                "        b.setdefault(r['cat'], []).append(float(r['val']))\n"
                "    return {c: {'count': len(vs), 'sum': sum(vs), 'avg': sum(vs) / len(vs)} for c, vs in b.items()}\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t3,
            service_idx=svc,
            domain="etl",
            fn_name=f"{p}top_k",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}top_k(rows: list[dict], k: int) -> list[dict]`.\n"
                "Return the top `k` rows sorted by `'val'` descending, breaking ties by `'id'` ascending."
            ),
            test_code=(
                f"top = {p}top_k([\n"
                "    {'id': 'b', 'cat': 'x', 'val': 20.0},\n"
                "    {'id': 'a', 'cat': 'y', 'val': 20.0},\n"
                "    {'id': 'c', 'cat': 'y', 'val': 5.0},\n"
                "], 2)\n"
                "assert [r['id'] for r in top] == ['a', 'b']"
            ),
            ref_code=(
                f"def {p}top_k(rows: list[dict], k: int) -> list[dict]:\n"
                "    return sorted(rows, key=lambda r: (-float(r['val']), str(r['id'])))[: max(0, k)]\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t4,
            service_idx=svc,
            domain="etl",
            fn_name=f"{p}format_summary",
            skill="s2",
            deps=(t2, t3),
            duration=2,
            prompt=(
                f"Write a Python function `{p}format_summary(agg: dict, top_rows: list[dict]) -> str`.\n"
                "Return a string containing each category name from `agg` and each `'id'` from `top_rows`."
            ),
            test_code=(
                f"txt = {p}format_summary({{'x': {{'count': 1, 'sum': 10.0, 'avg': 10.0}}}}, [{{'id': 'r9', 'cat': 'x', 'val': 10.0}}])\n"
                "assert isinstance(txt, str) and 'x' in txt and 'r9' in txt"
            ),
            ref_code=(
                f"def {p}format_summary(agg: dict, top_rows: list[dict]) -> str:\n"
                "    parts = [f\"{c}:{st['sum']:.1f}\" for c, st in sorted(agg.items())]\n"
                "    parts += [f\"top:{r['id']}\" for r in top_rows]\n"
                "    return ' | '.join(parts)\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t5,
            service_idx=svc,
            domain="etl",
            fn_name=f"{p}run_etl",
            skill="s2",
            deps=(t4,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}run_etl(lines: list[str], k: int = {k_def}) -> dict` calling the upstream functions\n"
                f"`{p}parse_csv`, `{p}filter_rows`, `{p}agg_by_cat`, `{p}top_k`, and `{p}format_summary`.\n"
                "Return `{'agg': ..., 'top': ..., 'report': ...}`."
            ),
            test_code=(
                f"res = {p}run_etl(['id, cat, val', f'a, food, {min_amt + 10.0}', f'b, tech, {min_amt + 20.0}', 'c, food, 0'], k=1)\n"
                "assert len(res['top']) == 1 and res['top'][0]['id'] == 'b' and 'food' in res['agg'] and 'b' in res['report']"
            ),
            ref_code=(
                f"def {p}run_etl(lines: list[str], k: int = {k_def}) -> dict:\n"
                f"    rows = {p}filter_rows({p}parse_csv(lines))\n"
                f"    agg = {p}agg_by_cat(rows)\n"
                f"    top = {p}top_k(rows, k)\n"
                f"    return {{'agg': agg, 'top': top, 'report': {p}format_summary(agg, top)}}\n"
            ),
        ),
    ]


def _make_graph_service(svc: int, tid_base: int) -> list[CodeTaskSpec]:
    """6-module directed-graph analytics microservice."""
    p = f"g{svc}_"
    t0, t1, t2, t3, t4, t5 = [f"T{tid_base + i:03d}" for i in range(6)]
    return [
        CodeTaskSpec(
            task_id=t0,
            service_idx=svc,
            domain="graph",
            fn_name=f"{p}build_adj",
            skill="s0",
            deps=(),
            duration=2,
            prompt=(
                f"Write a Python function `{p}build_adj(edges: list[tuple[str, str, int]]) -> dict[str, list[tuple[str, int]]]`.\n"
                "Build a directed weighted adjacency list mapping each source node `u` to `[(v, w), ...]` (include sink nodes with `[]`)."
            ),
            test_code=(
                f"adj = {p}build_adj([('a', 'b', 2), ('b', 'c', 3)])\n"
                "assert adj['a'] == [('b', 2)] and adj['b'] == [('c', 3)] and adj['c'] == []"
            ),
            ref_code=(
                f"def {p}build_adj(edges: list[tuple[str, str, int]]) -> dict[str, list[tuple[str, int]]]:\n"
                "    adj: dict[str, list[tuple[str, int]]] = {}\n"
                "    for u, v, w in edges:\n"
                "        adj.setdefault(u, []).append((v, int(w)))\n"
                "        adj.setdefault(v, [])\n"
                "    return adj\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t1,
            service_idx=svc,
            domain="graph",
            fn_name=f"{p}in_degrees",
            skill="s0",
            deps=(t0,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}in_degrees(adj: dict[str, list[tuple[str, int]]]) -> dict[str, int]`.\n"
                "Return the in-degree of every node present in `adj`."
            ),
            test_code=(
                f"deg = {p}in_degrees({{'a': [('b', 1), ('c', 2)], 'b': [('c', 1)], 'c': []}})\n"
                "assert deg == {'a': 0, 'b': 1, 'c': 2}"
            ),
            ref_code=(
                f"def {p}in_degrees(adj: dict[str, list[tuple[str, int]]]) -> dict[str, int]:\n"
                "    deg = {u: 0 for u in adj}\n"
                "    for u, nbrs in adj.items():\n"
                "        for v, _ in nbrs:\n"
                "            deg[v] = deg.get(v, 0) + 1\n"
                "    return deg\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t2,
            service_idx=svc,
            domain="graph",
            fn_name=f"{p}shortest_dist",
            skill="s1",
            deps=(t0,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}shortest_dist(adj: dict[str, list[tuple[str, int]]], src: str) -> dict[str, int]`.\n"
                "Compute non-negative shortest-path distances from `src` using Dijkstra's algorithm. Return distances for reachable nodes."
            ),
            test_code=(
                f"d = {p}shortest_dist({{'a': [('b', 5), ('c', 1)], 'c': [('b', 2)], 'b': []}}, 'a')\n"
                "assert d['a'] == 0 and d['c'] == 1 and d['b'] == 3"
            ),
            ref_code=(
                "import heapq\n"
                f"def {p}shortest_dist(adj: dict[str, list[tuple[str, int]]], src: str) -> dict[str, int]:\n"
                "    dist = {src: 0}\n"
                "    pq = [(0, src)]\n"
                "    while pq:\n"
                "        d, u = heapq.heappop(pq)\n"
                "        if d > dist.get(u, 10**18):\n"
                "            continue\n"
                "        for v, w in adj.get(u, []):\n"
                "            nd = d + w\n"
                "            if nd < dist.get(v, 10**18):\n"
                "                dist[v] = nd\n"
                "                heapq.heappush(pq, (nd, v))\n"
                "    return dist\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t3,
            service_idx=svc,
            domain="graph",
            fn_name=f"{p}topo_order",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}topo_order(adj: dict[str, list[tuple[str, int]]], deg: dict[str, int]) -> list[str]`.\n"
                "Return a valid topological ordering (breaking ties alphabetically) using Kahn's algorithm."
            ),
            test_code=(
                f"order = {p}topo_order({{'a': [('c', 1)], 'b': [('c', 1)], 'c': []}}, {{'a': 0, 'b': 0, 'c': 2}})\n"
                "assert order == ['a', 'b', 'c']"
            ),
            ref_code=(
                f"def {p}topo_order(adj: dict[str, list[tuple[str, int]]], deg: dict[str, int]) -> list[str]:\n"
                "    rem = dict(deg)\n"
                "    ready = sorted(u for u, d in rem.items() if d == 0)\n"
                "    out = []\n"
                "    while ready:\n"
                "        u = ready.pop(0)\n"
                "        out.append(u)\n"
                "        for v, _ in adj.get(u, []):\n"
                "            rem[v] -= 1\n"
                "            if rem[v] == 0:\n"
                "                ready.append(v)\n"
                "                ready.sort()\n"
                "    return out\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t4,
            service_idx=svc,
            domain="graph",
            fn_name=f"{p}reachable_sinks",
            skill="s2",
            deps=(t2, t3),
            duration=2,
            prompt=(
                f"Write a Python function `{p}reachable_sinks(adj: dict[str, list[tuple[str, int]]], dist: dict[str, int]) -> list[tuple[str, int]]`.\n"
                "Return sorted list of `(node, dist[node])` for all reachable nodes with out-degree 0."
            ),
            test_code=(
                f"sinks = {p}reachable_sinks({{'a': [('b', 1)], 'b': [], 'z': []}}, {{'a': 0, 'b': 1}})\n"
                "assert sinks == [('b', 1)]"
            ),
            ref_code=(
                f"def {p}reachable_sinks(adj: dict[str, list[tuple[str, int]]], dist: dict[str, int]) -> list[tuple[str, int]]:\n"
                "    return sorted((u, d) for u, d in dist.items() if not adj.get(u))\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t5,
            service_idx=svc,
            domain="graph",
            fn_name=f"{p}analyze_graph",
            skill="s2",
            deps=(t4,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}analyze_graph(edges: list[tuple[str, str, int]], src: str) -> dict` calling\n"
                f"`{p}build_adj`, `{p}in_degrees`, `{p}shortest_dist`, `{p}topo_order`, and `{p}reachable_sinks`.\n"
                "Return `{'topo': ..., 'dist': ..., 'sinks': ...}`."
            ),
            test_code=(
                f"res = {p}analyze_graph([('a', 'b', 2), ('a', 'c', 5), ('b', 'c', 1)], 'a')\n"
                "assert res['topo'] == ['a', 'b', 'c'] and res['dist']['c'] == 3 and res['sinks'] == [('c', 3)]"
            ),
            ref_code=(
                f"def {p}analyze_graph(edges: list[tuple[str, str, int]], src: str) -> dict:\n"
                f"    adj = {p}build_adj(edges)\n"
                f"    deg = {p}in_degrees(adj)\n"
                f"    dist = {p}shortest_dist(adj, src)\n"
                f"    topo = {p}topo_order(adj, deg)\n"
                f"    sinks = {p}reachable_sinks(adj, dist)\n"
                "    return {'topo': topo, 'dist': dist, 'sinks': sinks}\n"
            ),
        ),
    ]


def _make_sql_service(svc: int, tid_base: int) -> list[CodeTaskSpec]:
    """6-module in-memory relational SQL query engine microservice."""
    p = f"q{svc}_"
    t0, t1, t2, t3, t4, t5 = [f"T{tid_base + i:03d}" for i in range(6)]
    return [
        CodeTaskSpec(
            task_id=t0,
            service_idx=svc,
            domain="sql",
            fn_name=f"{p}tokenize",
            skill="s0",
            deps=(),
            duration=2,
            prompt=(
                f"Write a Python function `{p}tokenize(query: str) -> list[str]`.\n"
                "Split a simple SQL query string on whitespace, stripping trailing commas from column tokens.\n"
                "Example: `'SELECT id, name WHERE score >= 80'` -> `['SELECT', 'id', 'name', 'WHERE', 'score', '>=', '80']`."
            ),
            test_code=(
                f"toks = {p}tokenize('SELECT id, name WHERE score >= 80')\n"
                "assert toks == ['SELECT', 'id', 'name', 'WHERE', 'score', '>=', '80']"
            ),
            ref_code=(
                f"def {p}tokenize(query: str) -> list[str]:\n"
                "    return [t.rstrip(',') for t in query.split() if t.rstrip(',')]\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t1,
            service_idx=svc,
            domain="sql",
            fn_name=f"{p}parse_query",
            skill="s0",
            deps=(t0,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}parse_query(tokens: list[str]) -> dict`.\n"
                "Parse tokens of the form `SELECT <cols...> [WHERE <col> <op> <val>] [ORDER <col> ASC|DESC]`.\n"
                "Return `{'cols': list[str], 'where': tuple[str, str, str] | None, 'order': tuple[str, bool] | None}`\n"
                "where `order[1]` is `True` if `'DESC'` else `False`."
            ),
            test_code=(
                f"ast = {p}parse_query(['SELECT', 'id', 'score', 'WHERE', 'score', '>=', '80', 'ORDER', 'score', 'DESC'])\n"
                "assert ast['cols'] == ['id', 'score'] and ast['where'] == ('score', '>=', '80') and ast['order'] == ('score', True)"
            ),
            ref_code=(
                f"def {p}parse_query(tokens: list[str]) -> dict:\n"
                "    i = 1\n"
                "    cols = []\n"
                "    while i < len(tokens) and tokens[i] not in ('WHERE', 'ORDER'):\n"
                "        cols.append(tokens[i])\n"
                "        i += 1\n"
                "    where = None\n"
                "    if i < len(tokens) and tokens[i] == 'WHERE':\n"
                "        where = (tokens[i + 1], tokens[i + 2], tokens[i + 3])\n"
                "        i += 4\n"
                "    order = None\n"
                "    if i < len(tokens) and tokens[i] == 'ORDER':\n"
                "        order = (tokens[i + 1], tokens[i + 2].upper() == 'DESC')\n"
                "    return {'cols': cols, 'where': where, 'order': order}\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t2,
            service_idx=svc,
            domain="sql",
            fn_name=f"{p}filter_where",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}filter_where(rows: list[dict], where: tuple[str, str, str] | None) -> list[dict]`.\n"
                "If `where` is None return `list(rows)`. Otherwise `col, op, raw_val = where`.\n"
                "Support `op` in `('==', '!=', '>=', '<=', '>', '<')`; compare numerically as float if `row[col]` is int/float, else as str."
            ),
            test_code=(
                f"out = {p}filter_where([{{'id': '1', 'score': 90}}, {{'id': '2', 'score': 70}}], ('score', '>=', '80'))\n"
                "assert len(out) == 1 and out[0]['id'] == '1'"
            ),
            ref_code=(
                f"def {p}filter_where(rows: list[dict], where: tuple[str, str, str] | None) -> list[dict]:\n"
                "    if not where:\n"
                "        return list(rows)\n"
                "    col, op, raw = where\n"
                "    out = []\n"
                "    for r in rows:\n"
                "        lv = r[col]\n"
                "        rv = float(raw) if isinstance(lv, (int, float)) else str(raw)\n"
                "        if (op == '==' and lv == rv) or (op == '!=' and lv != rv) or (op == '>=' and lv >= rv) or (op == '<=' and lv <= rv) or (op == '>' and lv > rv) or (op == '<' and lv < rv):\n"
                "            out.append(r)\n"
                "    return out\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t3,
            service_idx=svc,
            domain="sql",
            fn_name=f"{p}sort_rows",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}sort_rows(rows: list[dict], order: tuple[str, bool] | None) -> list[dict]`.\n"
                "If `order` is None return `list(rows)`. Otherwise sort by `row[order[0]]` with `reverse=order[1]`."
            ),
            test_code=(
                f"out = {p}sort_rows([{{'id': 'a', 'v': 10}}, {{'id': 'b', 'v': 30}}], ('v', True))\n"
                "assert [r['id'] for r in out] == ['b', 'a']"
            ),
            ref_code=(
                f"def {p}sort_rows(rows: list[dict], order: tuple[str, bool] | None) -> list[dict]:\n"
                "    if not order:\n"
                "        return list(rows)\n"
                "    col, desc = order\n"
                "    return sorted(rows, key=lambda r: r[col], reverse=desc)\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t4,
            service_idx=svc,
            domain="sql",
            fn_name=f"{p}project_cols",
            skill="s2",
            deps=(t2, t3),
            duration=2,
            prompt=(
                f"Write a Python function `{p}project_cols(rows: list[dict], cols: list[str]) -> list[dict]`.\n"
                "Return new dicts keeping only keys listed in `cols` (if `cols == ['*']`, return shallow copies of all keys)."
            ),
            test_code=(
                f"out = {p}project_cols([{{'id': '1', 'name': 'x', 'score': 90}}], ['id', 'score'])\n"
                "assert out == [{'id': '1', 'score': 90}]"
            ),
            ref_code=(
                f"def {p}project_cols(rows: list[dict], cols: list[str]) -> list[dict]:\n"
                "    if cols == ['*']:\n"
                "        return [dict(r) for r in rows]\n"
                "    return [{c: r[c] for c in cols} for r in rows]\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t5,
            service_idx=svc,
            domain="sql",
            fn_name=f"{p}execute_query",
            skill="s2",
            deps=(t4,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}execute_query(rows: list[dict], query: str) -> list[dict]` calling\n"
                f"`{p}tokenize`, `{p}parse_query`, `{p}filter_where`, `{p}sort_rows`, and `{p}project_cols`."
            ),
            test_code=(
                f"res = {p}execute_query([{{'id': 'a', 'score': 70}}, {{'id': 'b', 'score': 95}}, {{'id': 'c', 'score': 85}}], 'SELECT id, score WHERE score >= 80 ORDER score DESC')\n"
                "assert res == [{'id': 'b', 'score': 95}, {'id': 'c', 'score': 85}]"
            ),
            ref_code=(
                f"def {p}execute_query(rows: list[dict], query: str) -> list[dict]:\n"
                f"    ast = {p}parse_query({p}tokenize(query))\n"
                f"    filtered = {p}filter_where(rows, ast['where'])\n"
                f"    ordered = {p}sort_rows(filtered, ast['order'])\n"
                f"    return {p}project_cols(ordered, ast['cols'])\n"
            ),
        ),
    ]


def _make_ledger_service(svc: int, tid_base: int) -> list[CodeTaskSpec]:
    """6-module double-entry financial ledger & risk audit microservice."""
    p = f"l{svc}_"
    limit_amt = float((svc % 4) * 500 + 1000)  # 1000, 1500, 2000, 2500
    t0, t1, t2, t3, t4, t5 = [f"T{tid_base + i:03d}" for i in range(6)]
    return [
        CodeTaskSpec(
            task_id=t0,
            service_idx=svc,
            domain="ledger",
            fn_name=f"{p}parse_entries",
            skill="s0",
            deps=(),
            duration=2,
            prompt=(
                f"Write a Python function `{p}parse_entries(lines: list[str]) -> list[dict]`.\n"
                "Each non-empty line has `'txn_id|debit_acct|credit_acct|amount'`.\n"
                "Return list of dicts `{'id': str, 'debit': str, 'credit': str, 'amount': float}` (skip blank lines)."
            ),
            test_code=(
                f"es = {p}parse_entries(['t1|cash|rev|250.5', '', 't2|exp|cash|50'])\n"
                "assert len(es) == 2 and es[0]['debit'] == 'cash' and abs(es[0]['amount'] - 250.5) < 1e-6"
            ),
            ref_code=(
                f"def {p}parse_entries(lines: list[str]) -> list[dict]:\n"
                "    out = []\n"
                "    for ln in lines:\n"
                "        if not ln.strip():\n"
                "            continue\n"
                "        tid, d, c, amt = [x.strip() for x in ln.split('|')]\n"
                "        out.append({'id': tid, 'debit': d, 'credit': c, 'amount': float(amt)})\n"
                "    return out\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t1,
            service_idx=svc,
            domain="ledger",
            fn_name=f"{p}validate_entries",
            skill="s0",
            deps=(t0,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}validate_entries(entries: list[dict]) -> list[dict]`.\n"
                "Keep only entries where `amount > 0` and `debit != credit`."
            ),
            test_code=(
                f"v = {p}validate_entries([{{'id': '1', 'debit': 'a', 'credit': 'b', 'amount': 10.0}}, {{'id': '2', 'debit': 'a', 'credit': 'a', 'amount': 5.0}}, {{'id': '3', 'debit': 'a', 'credit': 'b', 'amount': -1.0}}])\n"
                "assert len(v) == 1 and v[0]['id'] == '1'"
            ),
            ref_code=(
                f"def {p}validate_entries(entries: list[dict]) -> list[dict]:\n"
                "    return [e for e in entries if e['amount'] > 0 and e['debit'] != e['credit']]\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t2,
            service_idx=svc,
            domain="ledger",
            fn_name=f"{p}account_balances",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}account_balances(entries: list[dict]) -> dict[str, float]`.\n"
                "For each entry, add `amount` to `debit` account and subtract `amount` from `credit` account."
            ),
            test_code=(
                f"b = {p}account_balances([{{'id': '1', 'debit': 'cash', 'credit': 'rev', 'amount': 100.0}}])\n"
                "assert abs(b['cash'] - 100.0) < 1e-6 and abs(b['rev'] + 100.0) < 1e-6"
            ),
            ref_code=(
                f"def {p}account_balances(entries: list[dict]) -> dict[str, float]:\n"
                "    bal: dict[str, float] = {}\n"
                "    for e in entries:\n"
                "        bal[e['debit']] = bal.get(e['debit'], 0.0) + e['amount']\n"
                "        bal[e['credit']] = bal.get(e['credit'], 0.0) - e['amount']\n"
                "    return bal\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t3,
            service_idx=svc,
            domain="ledger",
            fn_name=f"{p}flag_large_txns",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}flag_large_txns(entries: list[dict], threshold: float = {limit_amt}) -> list[str]`.\n"
                "Return sorted list of `'id'` for entries with `amount >= threshold`."
            ),
            test_code=(
                f"fl = {p}flag_large_txns([{{'id': 'b', 'debit': 'x', 'credit': 'y', 'amount': {limit_amt + 100}}}, {{'id': 'a', 'debit': 'x', 'credit': 'y', 'amount': 10.0}}])\n"
                "assert fl == ['b']"
            ),
            ref_code=(
                f"def {p}flag_large_txns(entries: list[dict], threshold: float = {limit_amt}) -> list[str]:\n"
                "    return sorted(e['id'] for e in entries if e['amount'] >= threshold)\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t4,
            service_idx=svc,
            domain="ledger",
            fn_name=f"{p}is_balanced",
            skill="s2",
            deps=(t2, t3),
            duration=2,
            prompt=(
                f"Write a Python function `{p}is_balanced(balances: dict[str, float]) -> bool`.\n"
                "Return `True` if `abs(sum(balances.values())) < 1e-6` else `False`."
            ),
            test_code=(
                f"assert {p}is_balanced({{'cash': 50.0, 'rev': -50.0}}) is True and {p}is_balanced({{'cash': 50.0}}) is False"
            ),
            ref_code=(
                f"def {p}is_balanced(balances: dict[str, float]) -> bool:\n"
                "    return abs(sum(balances.values())) < 1e-6\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t5,
            service_idx=svc,
            domain="ledger",
            fn_name=f"{p}run_ledger_audit",
            skill="s2",
            deps=(t4,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}run_ledger_audit(lines: list[str]) -> dict` calling\n"
                f"`{p}parse_entries`, `{p}validate_entries`, `{p}account_balances`, `{p}flag_large_txns`, and `{p}is_balanced`.\n"
                "Return `{'balances': ..., 'flagged': ..., 'balanced': ...}`."
            ),
            test_code=(
                f"res = {p}run_ledger_audit(['t1|cash|rev|{limit_amt + 200}', 't2|exp|cash|50', 'bad|cash|cash|10'])\n"
                f"assert res['balanced'] is True and res['flagged'] == ['t1'] and abs(res['balances']['cash'] - ({limit_amt + 150})) < 1e-6"
            ),
            ref_code=(
                f"def {p}run_ledger_audit(lines: list[str]) -> dict:\n"
                f"    valid = {p}validate_entries({p}parse_entries(lines))\n"
                f"    bal = {p}account_balances(valid)\n"
                f"    flagged = {p}flag_large_txns(valid)\n"
                f"    return {{'balances': bal, 'flagged': flagged, 'balanced': {p}is_balanced(bal)}}\n"
            ),
        ),
    ]


def _make_search_service(svc: int, tid_base: int) -> list[CodeTaskSpec]:
    """6-module inverted full-text search & TF-IDF ranking microservice."""
    p = f"f{svc}_"
    t0, t1, t2, t3, t4, t5 = [f"T{tid_base + i:03d}" for i in range(6)]
    return [
        CodeTaskSpec(
            task_id=t0,
            service_idx=svc,
            domain="search",
            fn_name=f"{p}tokenize_text",
            skill="s0",
            deps=(),
            duration=2,
            prompt=(
                f"Write a Python function `{p}tokenize_text(text: str) -> list[str]`.\n"
                "Lowercase `text` and extract alphanumeric word tokens (`re.findall(r'[a-z0-9]+', text.lower())`)."
            ),
            test_code=(
                f"assert {p}tokenize_text('Hello, World 42!') == ['hello', 'world', '42']"
            ),
            ref_code=(
                "import re\n"
                f"def {p}tokenize_text(text: str) -> list[str]:\n"
                "    return re.findall(r'[a-z0-9]+', text.lower())\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t1,
            service_idx=svc,
            domain="search",
            fn_name=f"{p}build_index",
            skill="s0",
            deps=(t0,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}build_index(docs: dict[str, str]) -> dict[str, dict[str, int]]`.\n"
                f"Using `{p}tokenize_text`, build an inverted index mapping `term -> {{doc_id: term_freq}}`."
            ),
            test_code=(
                f"idx = {p}build_index({{'d1': 'cat dog cat', 'd2': 'dog bird'}})\n"
                "assert idx['cat'] == {'d1': 2} and idx['dog'] == {'d1': 1, 'd2': 1}"
            ),
            ref_code=(
                f"def {p}build_index(docs: dict[str, str]) -> dict[str, dict[str, int]]:\n"
                "    inv: dict[str, dict[str, int]] = {}\n"
                "    for did, txt in docs.items():\n"
                f"        for tok in {p}tokenize_text(txt):\n"
                "            inv.setdefault(tok, {})[did] = inv.setdefault(tok, {}).get(did, 0) + 1\n"
                "    return inv\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t2,
            service_idx=svc,
            domain="search",
            fn_name=f"{p}compute_idf",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}compute_idf(inv: dict[str, dict[str, int]], n_docs: int) -> dict[str, float]`.\n"
                "Compute smoothed IDF for each term: `math.log((n_docs + 1) / (len(postings) + 1)) + 1.0`."
            ),
            test_code=(
                f"idf = {p}compute_idf({{'rare': {{'d1': 1}}, 'common': {{'d1': 1, 'd2': 1}}}}, 2)\n"
                "assert idf['rare'] > idf['common'] > 0.0"
            ),
            ref_code=(
                "import math\n"
                f"def {p}compute_idf(inv: dict[str, dict[str, int]], n_docs: int) -> dict[str, float]:\n"
                "    return {t: math.log((n_docs + 1.0) / (len(p) + 1.0)) + 1.0 for t, p in inv.items()}\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t3,
            service_idx=svc,
            domain="search",
            fn_name=f"{p}score_query",
            skill="s1",
            deps=(t1,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}score_query(query_terms: list[str], inv: dict[str, dict[str, int]], idf: dict[str, float]) -> dict[str, float]`.\n"
                "For each term in `query_terms` present in `inv`, accumulate `tf * idf[term]` for each matching `doc_id`."
            ),
            test_code=(
                f"sc = {p}score_query(['cat', 'dog'], {{'cat': {{'d1': 2}}, 'dog': {{'d1': 1, 'd2': 1}}}}, {{'cat': 1.5, 'dog': 1.0}})\n"
                "assert abs(sc['d1'] - 4.0) < 1e-6 and abs(sc['d2'] - 1.0) < 1e-6"
            ),
            ref_code=(
                f"def {p}score_query(query_terms: list[str], inv: dict[str, dict[str, int]], idf: dict[str, float]) -> dict[str, float]:\n"
                "    scores: dict[str, float] = {}\n"
                "    for t in query_terms:\n"
                "        if t in inv:\n"
                "            w = idf.get(t, 1.0)\n"
                "            for did, tf in inv[t].items():\n"
                "                scores[did] = scores.get(did, 0.0) + tf * w\n"
                "    return scores\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t4,
            service_idx=svc,
            domain="search",
            fn_name=f"{p}rank_top_k",
            skill="s2",
            deps=(t2, t3),
            duration=2,
            prompt=(
                f"Write a Python function `{p}rank_top_k(scores: dict[str, float], k: int) -> list[tuple[str, float]]`.\n"
                "Return top `k` `(doc_id, score)` tuples sorted by `score` descending, breaking ties by `doc_id` ascending."
            ),
            test_code=(
                f"rk = {p}rank_top_k({{'d2': 2.0, 'd1': 2.0, 'd3': 0.5}}, 2)\n"
                "assert [d for d, _ in rk] == ['d1', 'd2']"
            ),
            ref_code=(
                f"def {p}rank_top_k(scores: dict[str, float], k: int) -> list[tuple[str, float]]:\n"
                "    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(0, k)]\n"
            ),
        ),
        CodeTaskSpec(
            task_id=t5,
            service_idx=svc,
            domain="search",
            fn_name=f"{p}search_corpus",
            skill="s2",
            deps=(t4,),
            duration=2,
            prompt=(
                f"Write a Python function `{p}search_corpus(docs: dict[str, str], query: str, k: int = 2) -> list[tuple[str, float]]` calling\n"
                f"`{p}tokenize_text`, `{p}build_index`, `{p}compute_idf`, `{p}score_query`, and `{p}rank_top_k`."
            ),
            test_code=(
                f"res = {p}search_corpus({{'d1': 'swarm agent mesh', 'd2': 'agent agent swarm', 'd3': 'unrelated text'}}, 'agent swarm', k=2)\n"
                "assert len(res) == 2 and res[0][0] == 'd2' and res[1][0] == 'd1'"
            ),
            ref_code=(
                f"def {p}search_corpus(docs: dict[str, str], query: str, k: int = 2) -> list[tuple[str, float]]:\n"
                f"    inv = {p}build_index(docs)\n"
                f"    idf = {p}compute_idf(inv, len(docs))\n"
                f"    scores = {p}score_query({p}tokenize_text(query), inv, idf)\n"
                f"    return {p}rank_top_k(scores, k)\n"
            ),
        ),
    ]


DOMAIN_BUILDERS = {
    "etl": _make_etl_service,
    "graph": _make_graph_service,
    "sql": _make_sql_service,
    "ledger": _make_ledger_service,
    "search": _make_search_service,
}
ALL_DOMAINS = ("etl", "graph", "sql", "ledger", "search")


def build_swarm_code_scenario(
    n_agents: int,
    seed: int = 950_000,
    p_crash: float = 0.05,
    domain: str = "mixed",
) -> tuple[Scenario, dict[str, CodeTaskSpec]]:
    """Build a deterministic SwarmCodeBench Scenario + real Python task specs for scale N.

    `domain` may be `"mixed"` (original alternating ETL/Graph suite), `"all"` (cycles all 5 domains),
    or a single domain in `("etl", "graph", "sql", "ledger", "search")`.
    Deliberately makes `s2` (integration/finalization skill) scarce (held by only ~12.5% of agents)
    so agents must coordinate via peer `grant` and recover from 5% crashes via `reclaim`.
    """
    n_services = SCALE_TO_SERVICES.get(n_agents, max(1, n_agents // 16))
    specs: dict[str, CodeTaskSpec] = {}
    tasks: dict[str, Task] = {}

    for svc in range(n_services):
        tid_base = svc * 6
        if domain == "mixed":
            svc_specs = _make_etl_service(svc, tid_base) if (svc % 2 == 0) else _make_graph_service(svc, tid_base)
        elif domain == "all":
            svc_specs = DOMAIN_BUILDERS[ALL_DOMAINS[svc % len(ALL_DOMAINS)]](svc, tid_base)
        elif domain in DOMAIN_BUILDERS:
            svc_specs = DOMAIN_BUILDERS[domain](svc, tid_base)
        else:
            raise ValueError(f"Unknown SwarmCodeBench domain: {domain}")
        for sp in svc_specs:
            specs[sp.task_id] = sp
            tasks[sp.task_id] = Task(
                id=sp.task_id,
                skill=sp.skill,
                duration=sp.duration,
                deps=tuple(sp.deps),
                deadline=58,
                priority=2 if sp.skill == "s2" else 1,
                fail_p=0.0,
                state=TaskState.OPEN if not sp.deps else TaskState.BLOCKED,
            )

    rng = random.Random(seed)
    agents: dict[str, AgentState] = {}
    n_s2_holders = max(1, n_agents // 8)
    s2_indices = set(range(0, n_agents, max(1, n_agents // n_s2_holders)))

    for i in range(n_agents):
        aid = f"A{i:04d}" if n_agents >= 1000 else (f"A{i:03d}" if n_agents >= 100 else f"A{i:02d}")
        if i in s2_indices:
            skills = ["s0", "s1", "s2"]
        else:
            # Split s0 / s1 specialization so agents also collaborate across early stages
            skills = ["s0"] if (i % 2 == 0) else ["s1"]
        agents[aid] = AgentState(id=aid, skills=frozenset(skills))

    aids = sorted(agents)

    # Scheduled crash events (~5% of agents crash mid-episode to test `reclaim`)
    failure_schedule: dict[int, list[dict[str, Any]]] = {}
    n_crash = max(1, int(round(n_agents * p_crash)))
    crash_candidates = [aids[i] for i in range(1, n_agents) if i not in s2_indices]
    rng.shuffle(crash_candidates)
    for cid in crash_candidates[:n_crash]:
        ctick = rng.randint(6, 36)
        failure_schedule.setdefault(ctick, []).append(
            {"type": "crash", "agent": cid, "down_ticks": rng.randint(3, 5)}
        )

    work_total = sum(t.duration for t in tasks.values())
    cfg = TaskGenConfig(family="swarm_code_bench", n_agents=n_agents, n_tasks=len(tasks), p_crash=p_crash)
    scenario = Scenario(
        seed=seed,
        cfg=cfg,
        tasks=tasks,
        agents=agents,
        failure_schedule=failure_schedule,
        critical_path=10,
        work_total=work_total,
        lb_makespan=max(10, math.ceil(work_total / max(1, n_agents))),
        earliest_finish={tid: 10 for tid in tasks},
        max_ticks_auto=60,
    )
    return scenario, specs


def verify_python_module(upstream_src: str, candidate_code: str, test_code: str) -> tuple[bool, str]:
    """Execute candidate Python code + unit test in a fresh isolated namespace."""
    ns: dict[str, Any] = {}
    try:
        if upstream_src:
            exec(compile(upstream_src, "<upstream>", "exec"), ns, ns)  # noqa: S102
        exec(compile(candidate_code, "<candidate>", "exec"), ns, ns)  # noqa: S102
        exec(compile(test_code, "<unit_test>", "exec"), ns, ns)  # noqa: S102
        return True, "PASS"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def extract_python_block(text: str) -> str:
    if "```python" in text:
        body = text.split("```python", 1)[1]
        return body.split("```", 1)[0].strip()
    if "```" in text:
        body = text.split("```", 1)[1]
        return body.split("```", 1)[0].strip()
    return text.strip()


def layout_circle_coords(n_agents: int) -> list[tuple[float, float]]:
    """Deterministic normalized [0,1]x[0,1] ring layout for canvas visualization."""
    coords = []
    for i in range(n_agents):
        ang = 2.0 * math.pi * i / max(1, n_agents)
        r = 0.42 if n_agents <= 64 else (0.36 + 0.08 * (i % 2))
        coords.append((round(0.5 + r * math.cos(ang), 4), round(0.5 + r * math.sin(ang), 4)))
    return coords


__all__ = [
    "CodeTaskSpec",
    "SCALE_TO_SERVICES",
    "build_swarm_code_scenario",
    "extract_python_block",
    "layout_circle_coords",
    "verify_python_module",
]
