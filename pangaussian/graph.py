"""Sparse mask association, majority filtering and 2D/3D hierarchy alignment."""

from collections import defaultdict
from dataclasses import dataclass

import networkx as nx
import numpy as np
from scipy import sparse


@dataclass
class Mask:
    view: int
    index: int
    points: np.ndarray
    pixels: np.ndarray  # sorted flat indices
    parent: int = -1


def incidence(rows, n):
    lengths = [len(r.points) for r in rows]
    indices = (
        np.concatenate([r.points for r in rows]) if rows else np.empty(0, np.int32)
    )
    return sparse.csr_matrix(
        (np.ones(len(indices), np.float32), indices, np.r_[0, np.cumsum(lengths)]),
        shape=(len(rows), n),
    )


def communities(rows, n, resolution, seed, reciprocal=False):
    x = incidence(rows, n)
    df = np.bincount(x.indices, minlength=n)
    np.maximum(df, 1, out=df)
    weight = np.log1p(df)
    np.reciprocal(weight, out=weight)
    del df
    weighted = np.empty_like(x.data)
    for start in range(0, len(weighted), 262144):
        stop = start + 262144
        weighted[start:stop] = weight[x.indices[start:stop]]
    del weight
    wx = sparse.csr_matrix((weighted, x.indices, x.indptr), shape=x.shape, copy=False)
    mass = np.asarray(wx.sum(axis=1)).ravel()
    xt = x.T.tocsr()
    views = np.array([r.view for r in rows])
    graph = nx.empty_graph(len(rows))
    # For the optional refinement store each mask's strongest match in each other view.
    choices = []
    for start in range(0, len(rows), 128):
        overlap = (wx[start : start + 128] @ xt).tocoo()
        a, b = overlap.row + start, overlap.col
        valid = views[a] != views[b]
        if not reciprocal:
            valid &= a < b
        a, b, common = a[valid], b[valid], overlap.data[valid]
        w = 0.5 * common * (1 / mass[a] + 1 / mass[b])
        shared = x[start : start + 128] @ xt
        if len(a):
            valid = (np.asarray(shared[a - start, b]).ravel() >= 5) & (w >= 0.005)
            a, b, w = a[valid], b[valid], w[valid]
            if reciprocal and len(a):
                # Sort by row, target view, decreasing weight, then deterministic node ID.
                order = np.lexsort((b, -w, views[b], a))
                a, b, w = a[order], b[order], w[order]
                best = np.r_[True, (a[1:] != a[:-1]) | (views[b[1:]] != views[b[:-1]])]
                choices.append((a[best], b[best], w[best]))
            else:
                graph.add_weighted_edges_from(zip(a.tolist(), b.tolist(), w.tolist()))
    if choices:
        a, b, w = (np.concatenate(parts) for parts in zip(*choices))
        directed = sparse.csr_matrix((w, (a, b)), shape=(len(rows), len(rows)))
        both = sparse.triu(directed.minimum(directed.T), k=1, format="coo")
        graph.add_weighted_edges_from(
            zip(both.row.tolist(), both.col.tolist(), both.data.tolist())
        )
    if graph.number_of_edges():
        if hasattr(nx.community, "louvain_communities"):
            groups = nx.community.louvain_communities(
                graph, weight="weight", resolution=resolution, seed=seed
            )
        else:
            import community

            partition = community.best_partition(
                graph, weight="weight", resolution=resolution, random_state=seed
            )
            by_label = defaultdict(list)
            for i, label in partition.items():
                by_label[label].append(i)
            groups = by_label.values()
    else:
        groups = [[i] for i in range(len(rows))]
    labels = np.empty(len(rows), np.int32)
    for j, group in enumerate(sorted(groups, key=min)):
        labels[list(group)] = j
    return labels


def votes(rows, ids, n):
    x = incidence(rows, n)
    nc = int(ids.max()) + 1
    assignment = sparse.csr_matrix(
        (np.ones(len(ids), np.float32), (np.arange(len(ids)), ids)),
        shape=(len(ids), nc),
    )
    counts = (assignment.T @ x).tocsr()
    counts.sort_indices()
    # Ties are deterministically resolved by the smaller community ID.
    best = np.zeros(n, np.float32)
    majority = np.full(n, -1, np.int32)
    for c in range(nc):
        lo, hi = counts.indptr[c : c + 2]
        pts, v = counts.indices[lo:hi], counts.data[lo:hi]
        keep = v > best[pts]
        best[pts[keep]], majority[pts[keep]] = v[keep], c
    return majority, counts


def associate(rows, n, resolution, seed, reciprocal=False):
    if not rows:
        raise ValueError("No valid projected masks")
    labels = communities(rows, n, resolution, seed, reciprocal)
    majority, original_counts = votes(rows, labels, n)
    del original_counts
    keep = []
    for i, row in enumerate(rows):
        _, count = np.unique(majority[row.points], return_counts=True)
        if np.count_nonzero(count > 0.2 * len(row.points)) < 2:
            keep.append(i)
    if not keep:
        raise ValueError("Graph filtering rejected every mask")
    rows = [rows[i] for i in keep]
    _, labels = np.unique(labels[keep], return_inverse=True)
    majority, membership = votes(rows, labels, n)
    return rows, labels, majority, membership


def associate_parts(parts, n, resolution, seed, reciprocal):
    """Vote in each parent's local index space, then restore global Gaussian IDs."""
    rows, groups, matrices = [], [], []
    labels = np.full(n, -1, np.int32)
    offset = 0
    for parent in sorted(parts):
        part = parts[parent]
        points, inverse = np.unique(
            np.concatenate([r.points for r in part]), return_inverse=True
        )
        local = []
        start = 0
        inverse = inverse.astype(np.int32, copy=False)
        for r in part:
            end = start + len(r.points)
            local.append(Mask(r.view, r.index, inverse[start:end], r.pixels, parent))
            start = end
        kept, ids, votes, mat = associate(
            local, len(points), resolution, seed, reciprocal
        )
        # Training consumes the original pixels and view IDs, not the local point IDs.
        original = {(r.view, r.index): r for r in part}
        rows.extend(original[r.view, r.index] for r in kept)
        valid = votes >= 0
        labels[points[valid]] = votes[valid] + offset
        groups.append(ids + offset)
        matrices.append(
            sparse.csr_matrix(
                (mat.data, points[mat.indices], mat.indptr), shape=(mat.shape[0], n)
            )
        )
        offset += mat.shape[0]
    return rows, np.concatenate(groups), labels, sparse.vstack(matrices, format="csr")


def aligned_parts(rows, parent_labels, n, used=frozenset()):
    groups = defaultdict(list)
    for r in rows:
        parent = parent_labels[r.points]
        ids, counts = np.unique(parent[parent >= 0], return_counts=True)
        if len(ids) and counts.max() > 0.7 * len(parent):
            k = ids[counts.argmax()]
            groups[int(k)].append(
                Mask(r.view, r.index, r.points[parent == k], r.pixels, int(k))
            )
    parts = defaultdict(list)
    for parent, group in groups.items():
        by_view = defaultdict(list)
        for i, r in enumerate(group):
            by_view[r.view].append(i)
        local = np.zeros(len(group), np.int32)
        for nodes in by_view.values():
            unions = []
            width = max(group[i].pixels[-1] for i in nodes) + 1
            for i in sorted(nodes, key=lambda j: -len(group[j].pixels)):
                pix = group[i].pixels
                depth = 0
                for union in unions:
                    if np.count_nonzero(union[pix]) <= 0.95 * len(pix):
                        break
                    depth += 1
                local[i] = depth
                if depth == len(unions):
                    unions.append(np.zeros(width, dtype=bool))
                unions[depth][pix] = True
        x = incidence(group, n)
        # Compact the columns to Gaussians actually present in this instance.
        _, compact = np.unique(x.indices, return_inverse=True)
        x = sparse.csr_matrix(
            (x.data, compact, x.indptr), shape=(len(group), int(compact.max()) + 1)
        )
        sizes = np.diff(x.indptr)
        xt = x.T.tocsr()
        dag = nx.DiGraph()
        dag.add_nodes_from(range(len(group)))
        for start in range(0, len(group), 128):
            overlap = (x[start : start + 128] @ xt).tocoo()
            child, par = overlap.row + start, overlap.col
            edges = (overlap.data > 0.7 * sizes[child]) & (
                overlap.data < 0.5 * sizes[par]
            )
            dag.add_edges_from(zip(par[edges].tolist(), child[edges].tolist()))
        global_level = np.zeros(len(group), np.int32)
        level = 0
        while dag:
            ratios = {i: dag.in_degree(i) / max(dag.degree(i), 1) for i in dag}
            lowest = min(ratios.values())
            removed = [i for i, r in ratios.items() if r < 0.1 or r == lowest]
            global_level[removed] = level
            dag.remove_nodes_from(removed)
            level += 1
        aligned = defaultdict(list)
        for local_level in np.unique(local):
            subset = np.flatnonzero(local == local_level)
            depth = int(np.argmax(np.bincount(global_level[subset])))
            aligned[depth].extend(group[i] for i in subset)
        # Previous supervisors supply the parent context for peeling and voting.
        # An unsplit parent can advance beyond a band it already consumed.
        for depth in sorted(k for k in aligned if k > 0):
            fresh = [r for r in aligned[depth] if (r.view, r.index) not in used]
            if fresh:
                parts[parent] = fresh
                break
    return parts
