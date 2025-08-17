import threading

from mpi4py import MPI
import sys
import time

class UnionFind:

    def __init__(self, initial_vertices, rank, size):
        self.parent = {v: v for v in initial_vertices}
        self.rank = {v: 0 for v in initial_vertices}
        self.rank_owner = rank
        self.size_total = size

    def _add_vertex(self, u):
        if u not in self.parent:
            self.parent[u] = u
            self.rank[u] = 0

    def find(self, u):
        self._add_vertex(u)
        root = u
        while self.parent[root] != root:
            root = self.parent[root]
        # if root != u and (u % self.size_total == self.rank_owner):
            self.parent[u] = root
        return root

    def union(self, u, v):
        ru = self.find(u)
        rv = self.find(v)
        if ru == rv:
            return False
        if ru < rv:
            self.parent[rv] = ru
        else:
            self.parent[ru] = rv
        return True

    def full_compress(self):
        for v in list(self.parent):
            self.find(v)

import struct

def read_binary_graph(filename):
    with open(filename, "rb") as f:
        n = struct.unpack("I", f.read(4))[0]
        m = struct.unpack("Q", f.read(8))[0]
        directed = struct.unpack("?", f.read(1))[0]
        align = struct.unpack("B", f.read(1))[0]

        # rows = struct.unpack(f"{n+1}Q", f.read(8 * (n+1)))
        rows = struct.unpack("{}Q".format(n + 1), f.read(8 * (n + 1)))
        # endV = struct.unpack(f"{m}I", f.read(4 * m))
        endV = struct.unpack("{}I".format(m), f.read(4 * m))
        # weights = struct.unpack(f"{m}d", f.read(8 * m))
        weights = struct.unpack("{}d".format(m), f.read(8 * m))

    edges = []
    edge_id = 0
    for u in range(n):
        for idx in range(rows[u], rows[u+1]):
            v = endV[idx]
            w = weights[idx]
            if u < v:
                edges.append((u, v, w, edge_id))
            edge_id += 1
    return edges, n

def write_binary_mst_file(mst_trees, filename):
    num_trees = len(mst_trees)
    all_edges = []
    tree_sizes = [len(tree) for tree in mst_trees]

    for tree in mst_trees:
        all_edges.extend(edge[3] for edge in tree)

    p_edge_list = []
    current = 0
    for size in tree_sizes:
        p_edge_list.append(current)
        current += size
        p_edge_list.append(current)

    with open(filename, "wb") as f:
        f.write(struct.pack("I", num_trees))
        f.write(struct.pack("Q", len(all_edges)))
        for boundary in p_edge_list:
            f.write(struct.pack("Q", boundary))
        for eid in all_edges:
            f.write(struct.pack("Q", eid))

    print(f"Binary MST written to {filename}")

def find_local_min_in_range(uf, edges, vertex_range, out_dict):

    start_u, end_u = vertex_range
    for (u, v, w, eid) in edges:
        if u < start_u or u >= end_u:
            continue

        ru = uf.find(u)
        rv = uf.find(v)
        if ru == rv:
            continue

        prev = out_dict.get(ru)
        if (prev is None) or (w < prev[2]):  # prev = (u',v',w',eid')
            out_dict[ru] = (u, v, w, eid)

        prev = out_dict.get(rv)
        if (prev is None) or (w < prev[2]):
            out_dict[rv] = (u, v, w, eid)


def compute_local_min_with_threads(uf, local_edges, n_vertices, num_threads=2):

    chunk_size = (n_vertices + num_threads - 1) // num_threads
    ranges = []
    for t in range(num_threads):
        start_u = t * chunk_size
        end_u = min(n_vertices, (t + 1) * chunk_size)
        if start_u < end_u:
            ranges.append((start_u, end_u))

    thread_dicts = [dict() for _ in ranges]
    threads = []

    for idx, vrange in enumerate(ranges):
        th = threading.Thread(
            target=find_local_min_in_range,
            args=(uf, local_edges, vrange, thread_dicts[idx])
        )
        th.start()
        threads.append(th)

    for th in threads:
        th.join()

    local_min = {}
    for td in thread_dicts:
        for root, edge in td.items():
            if (root not in local_min) or (edge[2] < local_min[root][2]):
                local_min[root] = edge

    return local_min


def distribute_edges(comm, edges):
    rank = comm.Get_rank()
    size = comm.Get_size()
    if rank == 0:
        chunks = [[] for _ in range(size)]
        for u, v, w, eid in edges:
            owner = min(u, v) % size
            # owner = eid % size
            chunks[owner].append((u, v, w, eid))
    else:
        chunks = None
    return comm.scatter(chunks, root=0)


def boruvka_mst(comm, local_edges, n_vertices):

    rank = comm.Get_rank()
    size = comm.Get_size()

    eid_seen = set()
    local_vertices = set()
    for u, v, *_ in local_edges:
        local_vertices.add(u)
        local_vertices.add(v)
    # print(f"rank{rank},local_vertices{local_vertices}")
    uf = UnionFind(local_vertices,rank, size)
    #
    # my_vertices = [v for v in range(n_vertices) if v % size == rank]
    # uf = UnionFind(my_vertices)

    local_mst_edges = []
    while True:
        uf.full_compress()

        # Оптимизируйте деталь в соответствии с требованиями
        #
        # local_min={}
        #
        # for u, v, w, eid in local_edges:
        #     ru, rv = uf.find(u), uf.find(v)
        #
        #     if ru == rv:
        #         continue
        #     if ru not in local_min or w < local_min[ru][2]:
        #         local_min[ru] = (u, v, w, eid)
        #     if rv not in local_min or w < local_min[rv][2]:
        #         local_min[rv] = (u, v, w, eid)

        local_min = compute_local_min_with_threads(
            uf, local_edges, n_vertices, num_threads=2
        )

        # print("rank",rank,"local_min",local_min)

        buckets_min = [[] for _ in range(size)]
        for root, edge in local_min.items():
            buckets_min[root % size].append((root, edge))
        # print("rank", rank, "buckets_min", buckets_min)
        recv_min = comm.alltoall(buckets_min)
        # print("recv_min",recv_min)

        global_min_local = {}  # root -> edge
        for bucket in recv_min:
            for root, edge in bucket:
                if root % size == rank:
                    w = edge[2]
                    if root not in global_min_local or w < global_min_local[root][2]:
                        global_min_local[root] = edge

        merged = 0
        merged_edges = []
        for root, edge in global_min_local.items():
            u, v, w, eid = edge
            # print(f"Rank {rank}: Checking edge ({u}, {v}) with weight {w}")
            # if eid in eid_seen:
            #     continue
            if uf.union(u, v):
                # print(f"Rank {rank}: Merging edge ({u}, {v})")
                merged += 1
                merged_edges.append(edge)
                # eid_seen.add(eid)
                # if rank == eid % size:
                local_mst_edges.append(edge)
                # local_mst_edges.append(edge)

        # print(f"rank - {rank},lost_mst_edges = {local_mst_edges},len(loost)={len(local_mst_edges)}")

        n_merged = comm.allreduce(merged, op=MPI.SUM)
        if n_merged == 0:
            break

        buckets_merge = [[] for _ in range(size)]
        for u, v, w, eid in merged_edges:
            buckets_merge[u % size].append((u, v, w, eid))
            # if v % size != u % size:
            #     buckets_merge[v % size].append((u, v, w, eid))

        recv_merge = comm.alltoall(buckets_merge)

        # print(f"rank = {rank},recv_merge = {recv_merge}")
        for bucket in recv_merge:
            for u, v, w, eid in bucket:
                uf.union(u, v)

        update_buckets = [[] for _ in range(size)]
        for v in uf.parent:
            owner = v % size
            update_buckets[owner].append((v, uf.parent[v]))

        recv_updates = comm.alltoall(update_buckets)

        owner_parent = {}
        for bucket in recv_updates:
            for v, p in bucket:
                if v % size == rank:
                    if v not in owner_parent or p < owner_parent[v]:
                        owner_parent[v] = p
                    if p not in uf.rank:
                        uf.rank[p] = 0

        send_buckets = [[] for _ in range(size)]
        for v, p in owner_parent.items():
            for r in range(size):
                send_buckets[r].append((v, p))

        recv_corrections = comm.alltoall(send_buckets)
        for bucket in recv_corrections:
            for v, p in bucket:
                uf.parent[v] = p
        uf.full_compress()


    # print(f"rank{rank},local_mst_edges={local_mst_edges},len(local)={len(local_mst_edges)}")

    buckets_out = [[] for _ in range(size)]
    for e in local_mst_edges:
        buckets_out[e[3] % size].append(e)
    buckets_in = comm.alltoall(buckets_out)

    unique_local = {}
    for bucket in buckets_in:
        for e in bucket:  # e = (u, v, w, eid)
            unique_local.setdefault(e[3], e)

    candidate_local = list(unique_local.values())

    all_candidate_locals = comm.allgather(candidate_local)

    candidate_all = {}
    for proc_list in all_candidate_locals:
        for u, v, w, eid in proc_list:
            candidate_all.setdefault(eid, (u, v, w, eid))

    edges = list(candidate_all.values())

    edges.sort(key=lambda x: (x[2], x[3]))

    uf_final = UnionFind(range(n_vertices), rank, size)
    mst_edges = []
    for u, v, w, eid in edges:
        if uf_final.union(u, v):
            mst_edges.append((u, v, w, eid))

    roots = {uf_final.find(v) for v in range(n_vertices)}
    trees = {r: [] for r in roots}

    for u, v, w, eid in mst_edges:
        trees[uf_final.find(u)].append((u, v, w, eid))

    mst_trees = list(trees.values())
    return mst_trees


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        edges, n_vertices = read_binary_graph(sys.argv[1])
    else:
        edges, n_vertices = None, None

    n_vertices = comm.bcast(n_vertices, root=0)

    local_edges = distribute_edges(comm, edges) if rank == 0 else comm.scatter(None, root=0)

    start_time = time.time()

    mst = boruvka_mst(comm, local_edges, n_vertices)
    end_time = time.time()

    if rank == 0:
        # print("Minimum Spanning Tree Edges:")
        # for tree_id, tree in enumerate(mst):
            # print(f"===== Tree {tree_id} =====")
            # for u, v, w, eid in tree:
            #     print(f"{u} - {v} : {w}[ID:{eid}]")
            # print(f"tree_id= {tree_id},length = {len(tree)}")
        print("Time taken: {}".format(end_time - start_time))
        total_weight = sum(w for tree in mst for _, _, w, _ in tree)
        print("Total MST Weight: {}".format(total_weight))
        print(f"Total number of trees {len(mst)}")
        # write_binary_mst_file(mst, "myMST.mst")

    MPI.Finalize()