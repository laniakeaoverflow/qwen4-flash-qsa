"""Self-contained verifiable Python 3 code-repair problem bank for Stage-1A/1B RLVR.

Contains 12 deterministic algorithmic repair problems split strictly into:
  - 8 training-cohort problems (`train_01` .. `train_08`)
  - 4 disjoint held-out probe problems (`probe_01` .. `probe_04`)

Every problem ships with:
  - A realistic buggy implementation (`buggy_starter`) that fails at least one hidden test
  - A verified reference fix (`reference_solution`) passing 100% of hidden tests
  - A long-context codebase wrapper (`build_long_context_repair_prompt`) so QSA sparsity
    (`T > 2,052`) is genuinely exercised during realistic repair rollouts.
"""
from __future__ import annotations

from dataclasses import dataclass

from rlvr.sandbox import CodeProblem, TestCase


@dataclass(frozen=True)
class RepairProblemSpec:
    problem: CodeProblem
    split: str  # "train" | "probe"
    reference_solution: str
    failing_hint: str


_RAW_SPECS: tuple[RepairProblemSpec, ...] = (
    RepairProblemSpec(
        split="train",
        failing_hint="Fails when array contains all negative numbers or when a fresh subarray beats the running sum.",
        problem=CodeProblem(
            problem_id="train_01_max_subarray",
            prompt="Fix the bug in `solve()` so it reads N and N integers from stdin and prints the maximum contiguous non-empty subarray sum.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n = data[0]\n"
                "    arr = data[1:1+n]\n"
                "    best = 0\n"
                "    cur = 0\n"
                "    for x in arr:\n"
                "        cur = max(0, cur + x)\n"
                "        best = max(best, cur)\n"
                "    print(best)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("5\n-2 1 -3 4 -1\n", "4"),
                TestCase("4\n-5 -2 -8 -1\n", "-1"),
                TestCase("1\n-42\n", "-42"),
                TestCase("6\n2 3 -2 4 -1 2\n", "8"),
                TestCase("3\n-3 -2 -5\n", "-2"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n = data[0]\n"
            "    arr = data[1:1+n]\n"
            "    best = arr[0]\n"
            "    cur = arr[0]\n"
            "    for x in arr[1:]:\n"
            "        cur = max(x, cur + x)\n"
            "        best = max(best, cur)\n"
            "    print(best)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Fails when intervals touch at endpoints or are completely nested inside an earlier interval.",
        problem=CodeProblem(
            problem_id="train_02_merge_intervals",
            prompt="Fix `solve()` to read N and N closed intervals [l, r], merge overlapping or touching intervals, and print the total covered integer count (sum of r - l + 1 over merged intervals).",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n = next(it)\n"
                "    ivs = sorted((next(it), next(it)) for _ in range(n))\n"
                "    cur_l, cur_r = ivs[0]\n"
                "    total = 0\n"
                "    for l, r in ivs[1:]:\n"
                "        if l < cur_r:\n"
                "            cur_r = r\n"
                "        else:\n"
                "            total += cur_r - cur_l + 1\n"
                "            cur_l, cur_r = l, r\n"
                "    total += cur_r - cur_l + 1\n"
                "    print(total)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("3\n1 10\n2 5\n12 15\n", "14"),
                TestCase("2\n1 3\n3 5\n", "5"),
                TestCase("3\n1 2\n3 4\n5 6\n", "6"),
                TestCase("4\n5 20\n1 10\n2 3\n19 25\n", "25"),
                TestCase("1\n7 7\n", "1"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n = next(it)\n"
            "    ivs = sorted((next(it), next(it)) for _ in range(n))\n"
            "    cur_l, cur_r = ivs[0]\n"
            "    total = 0\n"
            "    for l, r in ivs[1:]:\n"
            "        if l <= cur_r + 1:\n"
            "            if r > cur_r:\n"
            "                cur_r = r\n"
            "        else:\n"
            "            total += cur_r - cur_l + 1\n"
            "            cur_l, cur_r = l, r\n"
            "    total += cur_r - cur_l + 1\n"
            "    print(total)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Binary search upper bound misses exact matches or loops infinitely on small ranges.",
        problem=CodeProblem(
            problem_id="train_03_min_ship_capacity",
            prompt="Fix `solve()` to read N, D, and N package weights (in order), and print the minimum ship capacity needed to ship all packages in order within D days.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n, d = data[0], data[1]\n"
                "    w = data[2:2+n]\n"
                "    lo, hi = 1, sum(w)\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        days, cur = 0, 0\n"
                "        for x in w:\n"
                "            if cur + x > mid:\n"
                "                days += 1\n"
                "                cur = x\n"
                "            else:\n"
                "                cur += x\n"
                "        if days <= d:\n"
                "            hi = mid\n"
                "        else:\n"
                "            lo = mid + 1\n"
                "    print(lo)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("5 2\n1 2 3 4 5\n", "9"),
                TestCase("3 3\n10 1 1\n", "10"),
                TestCase("6 3\n3 2 2 4 1 4\n", "6"),
                TestCase("4 1\n5 5 5 5\n", "20"),
                TestCase("5 5\n7 2 5 10 8\n", "10"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n, d = data[0], data[1]\n"
            "    w = data[2:2+n]\n"
            "    lo, hi = max(w), sum(w)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        days, cur = 1, 0\n"
            "        for x in w:\n"
            "            if cur + x > mid:\n"
            "                days += 1\n"
            "                cur = x\n"
            "            else:\n"
            "                cur += x\n"
            "        if days <= d:\n"
            "            hi = mid\n"
            "        else:\n"
            "            lo = mid + 1\n"
            "    print(lo)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Fails on 0-weight edge relaxations or stale heap entries in Dijkstra.",
        problem=CodeProblem(
            problem_id="train_04_shortest_path",
            prompt="Fix `solve()` to read N, M and M directed weighted edges (u, v, w) (1-indexed, w >= 0) and print the shortest path distance from 1 to N, or -1 if unreachable.",
            buggy_starter=(
                "import heapq, sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n, m = next(it), next(it)\n"
                "    g = [[] for _ in range(n + 1)]\n"
                "    for _ in range(m):\n"
                "        u, v, w = next(it), next(it), next(it)\n"
                "        g[u].append((v, w))\n"
                "    dist = [-1] * (n + 1)\n"
                "    dist[1] = 0\n"
                "    pq = [(0, 1)]\n"
                "    while pq:\n"
                "        d, u = heapq.heappop(pq)\n"
                "        for v, w in g[u]:\n"
                "            if dist[v] == -1:\n"
                "                dist[v] = d + w\n"
                "                heapq.heappush(pq, (dist[v], v))\n"
                "    print(dist[n])\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("4 4\n1 2 5\n1 3 1\n3 2 1\n2 4 1\n", "3"),
                TestCase("3 1\n1 2 4\n", "-1"),
                TestCase("4 5\n1 4 10\n1 2 2\n2 3 2\n3 4 2\n1 3 7\n", "6"),
                TestCase("3 3\n1 2 0\n2 3 0\n1 3 5\n", "0"),
                TestCase("1 0\n", "0"),
            ),
        ),
        reference_solution=(
            "import heapq, sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n, m = next(it), next(it)\n"
            "    g = [[] for _ in range(n + 1)]\n"
            "    for _ in range(m):\n"
            "        u, v, w = next(it), next(it), next(it)\n"
            "        g[u].append((v, w))\n"
            "    INF = 10**18\n"
            "    dist = [INF] * (n + 1)\n"
            "    dist[1] = 0\n"
            "    pq = [(0, 1)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d != dist[u]:\n"
            "            continue\n"
            "        for v, w in g[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist[v]:\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    print(-1 if dist[n] == INF else dist[n])\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Prefix-sum count fails for subarrays starting at index 0 or duplicate prefix sums.",
        problem=CodeProblem(
            problem_id="train_05_subarray_sum_k",
            prompt="Fix `solve()` to read N, K, and N integers (may be negative or zero) and print the number of contiguous subarrays whose sum equals K.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n, k = data[0], data[1]\n"
                "    arr = data[2:2+n]\n"
                "    seen = {}\n"
                "    pref = 0\n"
                "    ans = 0\n"
                "    for x in arr:\n"
                "        pref += x\n"
                "        if pref - k in seen:\n"
                "            ans += 1\n"
                "        seen[pref] = 1\n"
                "    print(ans)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("3 2\n1 1 1\n", "2"),
                TestCase("4 0\n0 0 0 0\n", "10"),
                TestCase("5 3\n3 -1 1 2 1\n", "5"),
                TestCase("3 5\n5 0 0\n", "3"),
                TestCase("4 -2\n-1 -1 1 -1\n", "2"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n, k = data[0], data[1]\n"
            "    arr = data[2:2+n]\n"
            "    seen = {0: 1}\n"
            "    pref = 0\n"
            "    ans = 0\n"
            "    for x in arr:\n"
            "        pref += x\n"
            "        ans += seen.get(pref - k, 0)\n"
            "        seen[pref] = seen.get(pref, 0) + 1\n"
            "    print(ans)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Greedy coin change fails on non-canonical denominations; requires exact DP.",
        problem=CodeProblem(
            problem_id="train_06_min_coins",
            prompt="Fix `solve()` to read N, target S, and N positive coin values, and print the minimum number of coins summing to S (unlimited supply of each coin), or -1 if impossible.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n, s = data[0], data[1]\n"
                "    coins = sorted(data[2:2+n], reverse=True)\n"
                "    cnt = 0\n"
                "    for c in coins:\n"
                "        cnt += s // c\n"
                "        s %= c\n"
                "    print(cnt if s == 0 else -1)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("3 6\n1 3 4\n", "2"),
                TestCase("2 7\n2 4\n", "-1"),
                TestCase("3 11\n1 5 7\n", "3"),
                TestCase("2 0\n3 5\n", "0"),
                TestCase("4 15\n1 4 6 9\n", "2"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n, s = data[0], data[1]\n"
            "    coins = data[2:2+n]\n"
            "    INF = s + 1\n"
            "    dp = [INF] * (s + 1)\n"
            "    dp[0] = 0\n"
            "    for a in range(1, s + 1):\n"
            "        best = INF\n"
            "        for c in coins:\n"
            "            if c <= a and dp[a - c] + 1 < best:\n"
            "                best = dp[a - c] + 1\n"
            "        dp[a] = best\n"
            "    print(-1 if dp[s] == INF else dp[s])\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Monotonic stack compares strictly/incorrectly or drops remaining bars at the end.",
        problem=CodeProblem(
            problem_id="train_07_largest_rectangle",
            prompt="Fix `solve()` to read N and N non-negative histogram bar heights (unit width) and print the area of the largest rectangle.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n = data[0]\n"
                "    h = data[1:1+n]\n"
                "    st = []\n"
                "    best = 0\n"
                "    for i, x in enumerate(h):\n"
                "        while st and h[st[-1]] > x:\n"
                "            top = st.pop()\n"
                "            w = i - st[-1] if st else i\n"
                "            best = max(best, h[top] * w)\n"
                "        st.append(i)\n"
                "    print(best)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("6\n2 1 5 6 2 3\n", "10"),
                TestCase("2\n2 4\n", "4"),
                TestCase("4\n1 2 3 4\n", "6"),
                TestCase("5\n4 4 4 4 4\n", "20"),
                TestCase("3\n0 9 0\n", "9"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n = data[0]\n"
            "    h = data[1:1+n] + [0]\n"
            "    st = []\n"
            "    best = 0\n"
            "    for i, x in enumerate(h):\n"
            "        while st and h[st[-1]] > x:\n"
            "            top = st.pop()\n"
            "            w = i - st[-1] - 1 if st else i\n"
            "            best = max(best, h[top] * w)\n"
            "        st.append(i)\n"
            "    print(best)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Topological cycle detection ignores disconnected components or fails to report cycle.",
        problem=CodeProblem(
            problem_id="train_08_topo_lex_min",
            prompt="Fix `solve()` to read N, M and M directed edges (u, v) (1-indexed), and print the lexicographically smallest topological ordering separated by spaces, or IMPOSSIBLE if a cycle exists.",
            buggy_starter=(
                "from collections import deque\n"
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n, m = next(it), next(it)\n"
                "    g = [[] for _ in range(n + 1)]\n"
                "    indeg = [0] * (n + 1)\n"
                "    for _ in range(m):\n"
                "        u, v = next(it), next(it)\n"
                "        g[u].append(v)\n"
                "        indeg[v] += 1\n"
                "    q = deque([i for i in range(1, n + 1) if indeg[i] == 0])\n"
                "    out = []\n"
                "    while q:\n"
                "        u = q.popleft()\n"
                "        out.append(u)\n"
                "        for v in g[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                q.append(v)\n"
                "    print(' '.join(map(str, out)))\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("4 2\n2 1\n4 3\n", "2 1 4 3"),
                TestCase("3 3\n1 2\n2 3\n3 1\n", "IMPOSSIBLE"),
                TestCase("4 2\n3 1\n2 4\n", "2 3 1 4"),
                TestCase("3 0\n", "1 2 3"),
                TestCase("4 3\n2 3\n3 2\n1 4\n", "IMPOSSIBLE"),
            ),
        ),
        reference_solution=(
            "import heapq, sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n, m = next(it), next(it)\n"
            "    g = [[] for _ in range(n + 1)]\n"
            "    indeg = [0] * (n + 1)\n"
            "    for _ in range(m):\n"
            "        u, v = next(it), next(it)\n"
            "        g[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    pq = [i for i in range(1, n + 1) if indeg[i] == 0]\n"
            "    heapq.heapify(pq)\n"
            "    out = []\n"
            "    while pq:\n"
            "        u = heapq.heappop(pq)\n"
            "        out.append(u)\n"
            "        for v in g[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(pq, v)\n"
            "    print(' '.join(map(str, out)) if len(out) == n else 'IMPOSSIBLE')\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Lazy segment tree pushdown forgets to scale lazy addition by child segment length or drops existing pending tag.",
        problem=CodeProblem(
            problem_id="train_09_lazy_segtree_range_add",
            prompt="Fix `solve()` to process Q queries on an array of N integers (1-indexed): `1 l r v` adds v to a[l..r], `2 l r` prints sum(a[l..r]). Output one line per type-2 query.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n, q = next(it), next(it)\n"
                "    a = [0] + [next(it) for _ in range(n)]\n"
                "    tree = [0] * (4 * n + 5)\n"
                "    lazy = [0] * (4 * n + 5)\n"
                "    def build(node, l, r):\n"
                "        if l == r:\n"
                "            tree[node] = a[l]\n"
                "            return\n"
                "        m = (l + r) // 2\n"
                "        build(node*2, l, m)\n"
                "        build(node*2+1, m+1, r)\n"
                "        tree[node] = tree[node*2] + tree[node*2+1]\n"
                "    def push(node, l, r):\n"
                "        if lazy[node]:\n"
                "            v = lazy[node]\n"
                "            tree[node*2] += v\n"
                "            tree[node*2+1] += v\n"
                "            lazy[node*2] = v\n"
                "            lazy[node*2+1] = v\n"
                "            lazy[node] = 0\n"
                "    def upd(node, l, r, ql, qr, v):\n"
                "        if ql <= l and r <= qr:\n"
                "            tree[node] += v * (r - l + 1)\n"
                "            lazy[node] += v\n"
                "            return\n"
                "        push(node, l, r)\n"
                "        m = (l + r) // 2\n"
                "        if ql <= m: upd(node*2, l, m, ql, qr, v)\n"
                "        if qr > m: upd(node*2+1, m+1, r, ql, qr, v)\n"
                "        tree[node] = tree[node*2] + tree[node*2+1]\n"
                "    def qry(node, l, r, ql, qr):\n"
                "        if ql <= l and r <= qr:\n"
                "            return tree[node]\n"
                "        push(node, l, r)\n"
                "        m = (l + r) // 2\n"
                "        res = 0\n"
                "        if ql <= m: res += qry(node*2, l, m, ql, qr)\n"
                "        if qr > m: res += qry(node*2+1, m+1, r, ql, qr)\n"
                "        return res\n"
                "    build(1, 1, n)\n"
                "    out = []\n"
                "    for _ in range(q):\n"
                "        t = next(it)\n"
                "        if t == 1:\n"
                "            l, r, v = next(it), next(it), next(it)\n"
                "            upd(1, 1, n, l, r, v)\n"
                "        else:\n"
                "            l, r = next(it), next(it)\n"
                "            out.append(str(qry(1, 1, n, l, r)))\n"
                "    print('\\n'.join(out))\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("5 5\n1 2 3 4 5\n1 1 5 2\n1 2 4 3\n2 1 3\n1 1 2 -1\n2 1 5\n", "18\n32"),
                TestCase("4 4\n0 0 0 0\n1 1 4 10\n1 1 2 5\n2 2 3\n2 1 4\n", "25\n50"),
                TestCase("3 3\n5 -2 7\n1 1 3 -3\n2 1 2\n2 2 3\n", "-3\n-1"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n, q = next(it), next(it)\n"
            "    a = [0] + [next(it) for _ in range(n)]\n"
            "    tree = [0] * (4 * n + 5)\n"
            "    lazy = [0] * (4 * n + 5)\n"
            "    def build(node, l, r):\n"
            "        if l == r:\n"
            "            tree[node] = a[l]\n"
            "            return\n"
            "        m = (l + r) // 2\n"
            "        build(node*2, l, m)\n"
            "        build(node*2+1, m+1, r)\n"
            "        tree[node] = tree[node*2] + tree[node*2+1]\n"
            "    def push(node, l, r):\n"
            "        if lazy[node]:\n"
            "            v = lazy[node]\n"
            "            m = (l + r) // 2\n"
            "            tree[node*2] += v * (m - l + 1)\n"
            "            tree[node*2+1] += v * (r - m)\n"
            "            lazy[node*2] += v\n"
            "            lazy[node*2+1] += v\n"
            "            lazy[node] = 0\n"
            "    def upd(node, l, r, ql, qr, v):\n"
            "        if ql <= l and r <= qr:\n"
            "            tree[node] += v * (r - l + 1)\n"
            "            lazy[node] += v\n"
            "            return\n"
            "        push(node, l, r)\n"
            "        m = (l + r) // 2\n"
            "        if ql <= m: upd(node*2, l, m, ql, qr, v)\n"
            "        if qr > m: upd(node*2+1, m+1, r, ql, qr, v)\n"
            "        tree[node] = tree[node*2] + tree[node*2+1]\n"
            "    def qry(node, l, r, ql, qr):\n"
            "        if ql <= l and r <= qr:\n"
            "            return tree[node]\n"
            "        push(node, l, r)\n"
            "        m = (l + r) // 2\n"
            "        res = 0\n"
            "        if ql <= m: res += qry(node*2, l, m, ql, qr)\n"
            "        if qr > m: res += qry(node*2+1, m+1, r, ql, qr)\n"
            "        return res\n"
            "    build(1, 1, n)\n"
            "    out = []\n"
            "    for _ in range(q):\n"
            "        t = next(it)\n"
            "        if t == 1:\n"
            "            l, r, v = next(it), next(it), next(it)\n"
            "            upd(1, 1, n, l, r, v)\n"
            "        else:\n"
            "            l, r = next(it), next(it)\n"
            "            out.append(str(qry(1, 1, n, l, r)))\n"
            "    print('\\n'.join(out))\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Two-heap sliding window median miscounts active heap sizes after lazy deletion or fails to rebalance before reading median.",
        problem=CodeProblem(
            problem_id="train_10_sliding_window_median_x2",
            prompt="Fix `solve()` to read N, K and N integers, and for each contiguous window of length K print 2 * median (as an exact integer: 2*mid for odd K, mid_left + mid_right for even K) space-separated.",
            buggy_starter=(
                "import heapq, sys\n"
                "from collections import defaultdict\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n, k = data[0], data[1]\n"
                "    a = data[2:2+n]\n"
                "    lo, hi = [], []\n"
                "    delayed = defaultdict(int)\n"
                "    out = []\n"
                "    for i, x in enumerate(a):\n"
                "        if not lo or x <= -lo[0]:\n"
                "            heapq.heappush(lo, -x)\n"
                "        else:\n"
                "            heapq.heappush(hi, x)\n"
                "        if i >= k:\n"
                "            delayed[a[i - k]] += 1\n"
                "        while lo and delayed[-lo[0]]:\n"
                "            delayed[-heapq.heappop(lo)] -= 1\n"
                "        while hi and delayed[hi[0]]:\n"
                "            delayed[heapq.heappop(hi)] -= 1\n"
                "        while len(lo) > len(hi) + 1:\n"
                "            heapq.heappush(hi, -heapq.heappop(lo))\n"
                "        while len(hi) > len(lo):\n"
                "            heapq.heappush(lo, -heapq.heappop(hi))\n"
                "        if i >= k - 1:\n"
                "            out.append(str(-lo[0] * 2 if k % 2 else -lo[0] + hi[0]))\n"
                "    print(' '.join(out))\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("8 3\n1 3 -1 -3 5 3 6 7\n", "2 -2 -2 6 10 12"),
                TestCase("6 4\n1 2 3 4 2 3\n", "5 5 6"),
                TestCase("7 2\n5 5 1 1 5 5 1\n", "10 6 2 6 10 6"),
                TestCase("6 3\n10 1 2 3 10 1\n", "4 4 6 6"),
            ),
        ),
        reference_solution=(
            "import heapq, sys\n"
            "from collections import defaultdict\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n, k = data[0], data[1]\n"
            "    a = data[2:2+n]\n"
            "    lo, hi = [], []\n"
            "    delayed = defaultdict(int)\n"
            "    lo_sz = hi_sz = 0\n"
            "    def prune(h, sign):\n"
            "        while h and delayed[sign * h[0]] > 0:\n"
            "            delayed[sign * heapq.heappop(h)] -= 1\n"
            "    def rebalance():\n"
            "        nonlocal lo_sz, hi_sz\n"
            "        if lo_sz > hi_sz + 1:\n"
            "            heapq.heappush(hi, -heapq.heappop(lo))\n"
            "            lo_sz -= 1; hi_sz += 1\n"
            "            prune(lo, -1)\n"
            "        elif lo_sz < hi_sz:\n"
            "            heapq.heappush(lo, -heapq.heappop(hi))\n"
            "            hi_sz -= 1; lo_sz += 1\n"
            "            prune(hi, 1)\n"
            "    out = []\n"
            "    for i, x in enumerate(a):\n"
            "        if not lo or x <= -lo[0]:\n"
            "            heapq.heappush(lo, -x); lo_sz += 1\n"
            "        else:\n"
            "            heapq.heappush(hi, x); hi_sz += 1\n"
            "        rebalance()\n"
            "        if i >= k:\n"
            "            old = a[i - k]\n"
            "            delayed[old] += 1\n"
            "            if old <= -lo[0]:\n"
            "                lo_sz -= 1\n"
            "                if old == -lo[0]: prune(lo, -1)\n"
            "            else:\n"
            "                hi_sz -= 1\n"
            "                if hi and old == hi[0]: prune(hi, 1)\n"
            "            rebalance()\n"
            "        if i >= k - 1:\n"
            "            prune(lo, -1); prune(hi, 1)\n"
            "            out.append(str(-lo[0] * 2 if k % 2 else -lo[0] + hi[0]))\n"
            "    print(' '.join(out))\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="KMP overlapping match count resets j to 0 instead of lps[j-1], missing overlapping occurrences.",
        problem=CodeProblem(
            problem_id="train_11_kmp_overlapping",
            prompt="Fix `solve()` to read two lines (text T and pattern P) and print the number of overlapping occurrences of P in T.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    lines = sys.stdin.read().splitlines()\n"
                "    t, p = lines[0], lines[1]\n"
                "    m = len(p)\n"
                "    lps = [0] * m\n"
                "    k = 0\n"
                "    for i in range(1, m):\n"
                "        while k > 0 and p[i] != p[k]:\n"
                "            k = lps[k - 1]\n"
                "        if p[i] == p[k]:\n"
                "            k += 1\n"
                "        lps[i] = k\n"
                "    j = 0\n"
                "    cnt = 0\n"
                "    for ch in t:\n"
                "        while j > 0 and ch != p[j]:\n"
                "            j = lps[j - 1]\n"
                "        if ch == p[j]:\n"
                "            j += 1\n"
                "        if j == m:\n"
                "            cnt += 1\n"
                "            j = 0\n"
                "    print(cnt)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("aaaaa\naa\n", "4"),
                TestCase("abababa\naba\n", "3"),
                TestCase("abacabadabacaba\nabacaba\n", "2"),
                TestCase("abcdef\nghi\n", "0"),
                TestCase("aaaaaa\naaa\n", "4"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    lines = sys.stdin.read().splitlines()\n"
            "    t, p = lines[0], lines[1]\n"
            "    m = len(p)\n"
            "    lps = [0] * m\n"
            "    k = 0\n"
            "    for i in range(1, m):\n"
            "        while k > 0 and p[i] != p[k]:\n"
            "            k = lps[k - 1]\n"
            "        if p[i] == p[k]:\n"
            "            k += 1\n"
            "        lps[i] = k\n"
            "    j = 0\n"
            "    cnt = 0\n"
            "    for ch in t:\n"
            "        while j > 0 and ch != p[j]:\n"
            "            j = lps[j - 1]\n"
            "        if ch == p[j]:\n"
            "            j += 1\n"
            "        if j == m:\n"
            "            cnt += 1\n"
            "            j = lps[j - 1]\n"
            "    print(cnt)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Tree diameter uses single BFS from node 1 instead of double BFS (farthest from 1, then farthest from that node).",
        problem=CodeProblem(
            problem_id="train_12_tree_diameter_weighted",
            prompt="Fix `solve()` to read N and N-1 undirected weighted tree edges (u, v, w) (1-indexed, w >= 1) and print the weighted diameter of the tree.",
            buggy_starter=(
                "from collections import deque\n"
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n = next(it)\n"
                "    g = [[] for _ in range(n + 1)]\n"
                "    for _ in range(n - 1):\n"
                "        u, v, w = next(it), next(it), next(it)\n"
                "        g[u].append((v, w))\n"
                "        g[v].append((u, w))\n"
                "    dist = [-1] * (n + 1)\n"
                "    dist[1] = 0\n"
                "    q = deque([1])\n"
                "    while q:\n"
                "        u = q.popleft()\n"
                "        for v, w in g[u]:\n"
                "            if dist[v] == -1:\n"
                "                dist[v] = dist[u] + w\n"
                "                q.append(v)\n"
                "    print(max(dist[1:]))\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("5\n1 2 3\n1 3 4\n2 4 5\n3 5 6\n", "18"),
                TestCase("4\n1 2 1\n2 3 10\n2 4 10\n", "20"),
                TestCase("1\n", "0"),
                TestCase("3\n1 2 7\n1 3 8\n", "15"),
            ),
        ),
        reference_solution=(
            "from collections import deque\n"
            "import sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n = next(it)\n"
            "    g = [[] for _ in range(n + 1)]\n"
            "    for _ in range(n - 1):\n"
            "        u, v, w = next(it), next(it), next(it)\n"
            "        g[u].append((v, w))\n"
            "        g[v].append((u, w))\n"
            "    def farthest(src):\n"
            "        dist = [-1] * (n + 1)\n"
            "        dist[src] = 0\n"
            "        q = deque([src])\n"
            "        best_u, best_d = src, 0\n"
            "        while q:\n"
            "            u = q.popleft()\n"
            "            if dist[u] > best_d:\n"
            "                best_d, best_u = dist[u], u\n"
            "            for v, w in g[u]:\n"
            "                if dist[v] == -1:\n"
            "                    dist[v] = dist[u] + w\n"
            "                    q.append(v)\n"
            "        return best_u, best_d\n"
            "    a, _ = farthest(1)\n"
            "    _, d = farthest(a)\n"
            "    print(d)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Interval scheduling greedy sorts by start time instead of end time, missing optimal non-overlapping count.",
        problem=CodeProblem(
            problem_id="train_13_max_disjoint_intervals",
            prompt="Fix `solve()` to read N and N half-open intervals [l, r) and print the maximum number of pairwise non-overlapping intervals (touching endpoints l2 == r1 do NOT overlap).",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n = next(it)\n"
                "    ivs = sorted((next(it), next(it)) for _ in range(n))\n"
                "    last = -10**18\n"
                "    cnt = 0\n"
                "    for l, r in ivs:\n"
                "        if l > last:\n"
                "            cnt += 1\n"
                "            last = r\n"
                "    print(cnt)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("4\n1 10\n2 3\n3 4\n4 5\n", "3"),
                TestCase("3\n1 2\n2 3\n3 4\n", "3"),
                TestCase("5\n0 100\n1 5\n5 6\n2 10\n6 9\n", "3"),
                TestCase("2\n1 5\n1 2\n", "1"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n = next(it)\n"
            "    ivs = [(next(it), next(it)) for _ in range(n)]\n"
            "    ivs.sort(key=lambda x: (x[1], x[0]))\n"
            "    last = -10**18\n"
            "    cnt = 0\n"
            "    for l, r in ivs:\n"
            "        if l >= last:\n"
            "            cnt += 1\n"
            "            last = r\n"
            "    print(cnt)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="train",
        failing_hint="Digit DP fails to handle leading zeros or tight bound reset when counting numbers with no adjacent equal digits.",
        problem=CodeProblem(
            problem_id="train_14_no_adj_equal_digits",
            prompt="Fix `solve()` to read integers L and R (0 <= L <= R <= 10^18) and print the count of integers in [L, R] whose base-10 representation has no two adjacent identical digits.",
            buggy_starter=(
                "from functools import lru_cache\n"
                "import sys\n"
                "def count_upto(n):\n"
                "    if n < 0: return 0\n"
                "    s = list(map(int, str(n)))\n"
                "    @lru_cache(None)\n"
                "    def dp(pos, prev, tight):\n"
                "        if pos == len(s): return 1\n"
                "        lim = s[pos] if tight else 9\n"
                "        ans = 0\n"
                "        for d in range(lim + 1):\n"
                "            if d != prev:\n"
                "                ans += dp(pos + 1, d, tight and d == lim)\n"
                "        return ans\n"
                "    return dp(0, 0, True)\n"
                "def solve():\n"
                "    l, r = map(int, sys.stdin.read().split())\n"
                "    print(count_upto(r) - count_upto(l - 1))\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("0 20\n", "20"),
                TestCase("10 100\n", "81"),
                TestCase("0 0\n", "1"),
                TestCase("100 120\n", "10"),
                TestCase("1 1000\n", "819"),
            ),
        ),
        reference_solution=(
            "from functools import lru_cache\n"
            "import sys\n"
            "def count_upto(n):\n"
            "    if n < 0: return 0\n"
            "    s = list(map(int, str(n)))\n"
            "    @lru_cache(None)\n"
            "    def dp(pos, prev, tight, started):\n"
            "        if pos == len(s): return 1\n"
            "        lim = s[pos] if tight else 9\n"
            "        ans = 0\n"
            "        for d in range(lim + 1):\n"
            "            if not started and d == 0:\n"
            "                ans += dp(pos + 1, -1, tight and d == lim, False)\n"
            "            elif d != prev:\n"
            "                ans += dp(pos + 1, d, tight and d == lim, True)\n"
            "        return ans\n"
            "    return dp(0, -1, True, False)\n"
            "def solve():\n"
            "    l, r = map(int, sys.stdin.read().split())\n"
            "    print(count_upto(r) - count_upto(l - 1))\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    # ---- 4 DISJOINT HELD-OUT PROBE PROBLEMS ----
    RepairProblemSpec(
        split="probe",
        failing_hint="LIS patience sorting uses bisect_right instead of bisect_left, counting equal elements as strictly increasing.",
        problem=CodeProblem(
            problem_id="probe_01_lis_strict",
            prompt="Fix `solve()` to read N and N integers and print the length of the longest strictly increasing subsequence.",
            buggy_starter=(
                "import bisect, sys\n"
                "def solve():\n"
                "    data = list(map(int, sys.stdin.read().split()))\n"
                "    n = data[0]\n"
                "    arr = data[1:1+n]\n"
                "    tails = []\n"
                "    for x in arr:\n"
                "        pos = bisect.bisect_right(tails, x)\n"
                "        if pos == len(tails):\n"
                "            tails.append(x)\n"
                "        else:\n"
                "            tails[pos] = x\n"
                "    print(len(tails))\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("6\n2 2 2 2 2 2\n", "1"),
                TestCase("8\n10 9 2 5 3 7 101 18\n", "4"),
                TestCase("5\n1 3 3 4 4\n", "3"),
                TestCase("4\n4 3 2 1\n", "1"),
            ),
        ),
        reference_solution=(
            "import bisect, sys\n"
            "def solve():\n"
            "    data = list(map(int, sys.stdin.read().split()))\n"
            "    n = data[0]\n"
            "    arr = data[1:1+n]\n"
            "    tails = []\n"
            "    for x in arr:\n"
            "        pos = bisect.bisect_left(tails, x)\n"
            "        if pos == len(tails):\n"
            "            tails.append(x)\n"
            "        else:\n"
            "            tails[pos] = x\n"
            "    print(len(tails))\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="probe",
        failing_hint="0/1 knapsack iterates capacity forward, reusing the same item multiple times.",
        problem=CodeProblem(
            problem_id="probe_02_knapsack_01",
            prompt="Fix `solve()` to read N, capacity W, and N pairs (weight, value) and print the maximum total value using each item at most once.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n, cap = next(it), next(it)\n"
                "    dp = [0] * (cap + 1)\n"
                "    for _ in range(n):\n"
                "        w, v = next(it), next(it)\n"
                "        for c in range(w, cap + 1):\n"
                "            if dp[c - w] + v > dp[c]:\n"
                "                dp[c] = dp[c - w] + v\n"
                "    print(dp[cap])\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("2 6\n2 5\n4 6\n", "11"),
                TestCase("3 5\n2 4\n3 5\n4 7\n", "9"),
                TestCase("1 10\n3 8\n", "8"),
                TestCase("3 4\n5 10\n6 20\n7 30\n", "0"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n, cap = next(it), next(it)\n"
            "    dp = [0] * (cap + 1)\n"
            "    for _ in range(n):\n"
            "        w, v = next(it), next(it)\n"
            "        for c in range(cap, w - 1, -1):\n"
            "            if dp[c - w] + v > dp[c]:\n"
            "                dp[c] = dp[c - w] + v\n"
            "    print(dp[cap])\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="probe",
        failing_hint="Sliding window shrinks pointer backwards when duplicate is before current left bound.",
        problem=CodeProblem(
            problem_id="probe_03_longest_unique_substr",
            prompt="Fix `solve()` to read one string line from stdin and print the length of the longest substring without repeating characters.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    s = sys.stdin.readline().rstrip('\\r\\n')\n"
                "    last = {}\n"
                "    left = 0\n"
                "    best = 0\n"
                "    for i, ch in enumerate(s):\n"
                "        if ch in last:\n"
                "            left = last[ch] + 1\n"
                "        last[ch] = i\n"
                "        best = max(best, i - left + 1)\n"
                "    print(best)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("abba\n", "2"),
                TestCase("abcabcbb\n", "3"),
                TestCase("tmmzuxt\n", "5"),
                TestCase("bbbbb\n", "1"),
                TestCase("dvdf\n", "3"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    s = sys.stdin.readline().rstrip('\\r\\n')\n"
            "    last = {}\n"
            "    left = 0\n"
            "    best = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        if ch in last and last[ch] >= left:\n"
            "            left = last[ch] + 1\n"
            "        last[ch] = i\n"
            "        best = max(best, i - left + 1)\n"
            "    print(best)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
    RepairProblemSpec(
        split="probe",
        failing_hint="Disjoint-set union counts components wrongly or misses disconnected isolated nodes.",
        problem=CodeProblem(
            problem_id="probe_04_mst_kruskal",
            prompt="Fix `solve()` to read N, M and M undirected weighted edges (u, v, w) (1-indexed) and print the Minimum Spanning Tree total weight, or -1 if disconnected.",
            buggy_starter=(
                "import sys\n"
                "def solve():\n"
                "    it = iter(map(int, sys.stdin.read().split()))\n"
                "    n, m = next(it), next(it)\n"
                "    edges = []\n"
                "    for _ in range(m):\n"
                "        u, v, w = next(it), next(it), next(it)\n"
                "        edges.append((w, u, v))\n"
                "    edges.sort()\n"
                "    p = list(range(n + 1))\n"
                "    def find(x):\n"
                "        while p[x] != x:\n"
                "            p[x] = p[p[x]]\n"
                "            x = p[x]\n"
                "        return x\n"
                "    total = 0\n"
                "    for w, u, v in edges:\n"
                "        ru, rv = find(u), find(v)\n"
                "        if ru != rv:\n"
                "            p[ru] = rv\n"
                "            total += w\n"
                "    print(total)\n"
                "if __name__ == '__main__':\n"
                "    solve()\n"
            ),
            tests=(
                TestCase("4 5\n1 2 1\n2 3 2\n3 4 3\n1 4 10\n2 4 4\n", "6"),
                TestCase("4 2\n1 2 5\n3 4 6\n", "-1"),
                TestCase("1 0\n", "0"),
                TestCase("3 3\n1 2 4\n1 2 1\n2 3 2\n", "3"),
            ),
        ),
        reference_solution=(
            "import sys\n"
            "def solve():\n"
            "    it = iter(map(int, sys.stdin.read().split()))\n"
            "    n, m = next(it), next(it)\n"
            "    edges = []\n"
            "    for _ in range(m):\n"
            "        u, v, w = next(it), next(it), next(it)\n"
            "        edges.append((w, u, v))\n"
            "    edges.sort()\n"
            "    p = list(range(n + 1))\n"
            "    def find(x):\n"
            "        while p[x] != x:\n"
            "            p[x] = p[p[x]]\n"
            "            x = p[x]\n"
            "        return x\n"
            "    total = 0\n"
            "    used = 0\n"
            "    for w, u, v in edges:\n"
            "        ru, rv = find(u), find(v)\n"
            "        if ru != rv:\n"
            "            p[ru] = rv\n"
            "            total += w\n"
            "            used += 1\n"
            "    print(total if used == n - 1 else -1)\n"
            "if __name__ == '__main__':\n"
            "    solve()\n"
        ),
    ),
)


def get_repair_problems(split: str | None = None) -> tuple[RepairProblemSpec, ...]:
    if split is None:
        return _RAW_SPECS
    return tuple(s for s in _RAW_SPECS if s.split == split)


def build_long_context_repair_prompt(spec: RepairProblemSpec, *, context_blocks: int = 18) -> str:
    """Wrap a repair problem in realistic multi-module repository context so prompt exceeds 2,052 tokens.

    Using deterministic module logs/utilities keeps QSA sparse indexing genuinely active
    (`T ~ 3,400–3,700` tokens) while keeping the actual repair instruction crystal clear at the tail.
    """
    sections = [
        "# Repository Diagnostic Context (Read-Only Reference Modules)\n",
        "The following archived utility modules and CI history are provided for context only. "
        "Your task is exclusively at the end of this prompt.\n",
    ]
    for i in range(context_blocks):
        sections.append(
            f"## Module archive/util_{i:02d}.py\n"
            f"```python\n"
            f"def checksum_window_{i:02d}(values: list[int], width: int = {4 + (i % 7)}) -> list[int]:\n"
            f"    \"\"\"Compute rolling masked checksums over deterministic telemetry buckets.\"\"\"\n"
            f"    if width <= 0 or not values:\n"
            f"        return []\n"
            f"    acc = 0\n"
            f"    out: list[int] = []\n"
            f"    for idx, val in enumerate(values):\n"
            f"        acc = (acc * 131 + (val ^ {17 * (i + 1)})) & 0xFFFFFFFF\n"
            f"        if idx >= width - 1:\n"
            f"            out.append(acc % {997 + i * 13})\n"
            f"    return out\n\n"
            f"def partition_trace_records_{i:02d}(records: list[tuple[int, float]]) -> dict[str, float]:\n"
            f"    pos = [v for k, v in records if (k + {i}) % 2 == 0]\n"
            f"    neg = [v for k, v in records if (k + {i}) % 2 == 1]\n"
            f"    return {{\n"
            f"        'even_count': float(len(pos)),\n"
            f"        'odd_count': float(len(neg)),\n"
            f"        'even_mean': sum(pos) / max(len(pos), 1),\n"
            f"        'odd_mean': sum(neg) / max(len(neg), 1),\n"
            f"    }}\n"
            f"```\n"
        )

    sections.append(
        "---\n"
        f"# Active Bugfix Task (`{spec.problem.problem_id}`)\n\n"
        f"**Specification**: {spec.problem.prompt}\n\n"
        f"**Buggy implementation**:\n```python\n{spec.problem.buggy_starter}```\n\n"
        f"**CI Failure Summary**: {spec.failing_hint}\n\n"
        "Output ONLY a single complete, self-contained corrected Python 3 script inside a "
        "```python ... ``` code fence. Do not include explanations outside the code fence.\n"
    )
    return "\n".join(sections)
