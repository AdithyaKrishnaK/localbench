"""Frozen pure reference oracles from original hard/build.py (SHA in manifest)."""
def shortest(x):
    a, k = x
    return min((j - i for i in range(len(a)) for j in range(i + 1, len(a) + 1) if sum(a[i:j]) >= k), default=-1)

def schedule(x):
    z = [0] * (1 + max((b for a, b, w in x), default=0))
    for t in range(1, len(z)):
        z[t] = max([z[t - 1]] + [z[a] + w for a, b, w in x if b == t])
    return z[-1]

def flips(x):
    s, k = x
    a = list(map(int, s))
    count = 0
    for i in range(len(a) - k + 1):
        if a[i] == 0:
            count += 1
            for j in range(i, i + k):
                a[j] ^= 1
    return count if all(a) else -1

def swaps(x):
    a, b = x
    return sum((a[i] > a[j] + b for i in range(len(a)) for j in range(i + 1, len(a))))

def paths(x):
    n = len(x)
    dp = [0] * n
    dp[0] = 1
    for r in x:
        for j, v in enumerate(r):
            dp[j] = 0 if v else dp[j] + (dp[j - 1] if j else 0)
    return dp[-1]

def rotation(x):
    return min((x[i:] + x[:i] for i in range(len(x))), default='')

def cover(x):
    s, t = x
    return min((s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if all((s[i:j].count(c) >= t.count(c) for c in set(t)))), key=len, default='')

def ttl(x):
    cap, ops = x
    cache = {}
    out = []
    for time, key in ops:
        cache = {k: v for k, v in cache.items() if v > time}
        out.append(int(key in cache))
        cache.pop(key, None)
        cache[key] = time + 4
        if len(cache) > cap:
            del cache[next(iter(cache))]
    return out

def merge(x):
    z = []
    for a, b in sorted(x):
        if z and a < z[-1][1]:
            z[-1][1] = max(z[-1][1], b)
        else:
            z.append([a, b])
    return z

def groups(x):
    n, edges = x
    labels = list(range(n))
    for a, b in edges:
        u, v = (labels[a], labels[b])
        labels = [u if k == v else k for k in labels]
    return len(set(labels))

def prefix(x):
    a, k = x
    return sum((sum(a[i:j]) == k for i in range(len(a)) for j in range(i + 1, len(a) + 1)))

def unique(x):
    return [a for i, a in enumerate(x) if a not in x[:i]]

def gaps(x):
    return max([0] + [b - a for a, b in zip(sorted(x), sorted(x)[1:])])
