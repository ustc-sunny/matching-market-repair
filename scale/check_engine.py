from delayed import *


def check():
    v.check_pool()
    random.seed(724)
    acc = collections.Counter()
    for step in range(250):
        n = random.randint(1, 7)
        m = random.randint(1, 10)
        b = "ABCDEFG"[:n]
        j = "abcdefghij"[:m]
        g.setup(
            [x + y for x in b for y in j if random.random() < 0.78] or ["Aa"],
            {y: "".join(random.sample(b, n)) for y in j},
        )
        a.configure()
        ref = v.target({e: random.uniform(-0.1, 0.5) for e in g.E}, set())
        c = Server(ref)
        for z in range(12):
            x = [-0.1, -0.05, 0.0, 0.001, 0.003, 0.005, 0.01, 0.015, 0.02, 0.03, 0.1]
            if z % 3 == 0:
                box = {e: np.repeat(random.choice(x), 2) for e in g.E}
            elif z % 3 == 1:
                box = {e: sorted(random.choices(x, k=2)) for e in g.E}
            else:
                box = {e: (0.5, 0.6) if e in ref else (-0.2, -0.1) for e in g.E}
            ans, test = g.certify(box, ref)
            got, sol = c.solve(list(box.values()))
            assert got == [None, "renew", "lock", "propose"].index(test) and sol == (
                None if ans is None else sorted(ans)
            ), (test, got, ans, sol)
            acc[got] += 1
        c.close()
    print("PYTHON AND C++ AGREEMENT", acc)
    for m in M:
        job = (10, 801, 0, m)
        data = dataset(*job[:3])
        for f in F:
            z, T, st = run(data, job, f, True, True)
            w, Y, q = run(data, job, f, True)
            assert (
                all(z[k] == w[k] for k in z if k != "cpu")
                and np.array_equal(T, Y)
                and np.array_equal(st, q)
            )
            verify_trace(job, data, z, T, st)
            print("FULL VS INCREMENTAL", m, f, z["issued"], z["checks"], z["full"])
    print("TEST PASS")


if __name__ == "__main__":
    check()
