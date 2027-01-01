"""Run one initialization, repair or renewal from a drained checkpoint."""

from frontier import g, a, ctrl, frontier
import frontier as orig


def stage(
    cp, R, draw, policy, method, H, shadow=False, extra=None, *, incremental=True
):
    phases = []

    def schedule(st, rule, z):
        box = {e: q.plan for e, q in st.items()}
        if method == "batch":
            capture = []

            def get_front(b, r):
                sel = frontier(b, r)
                capture.append(sel)
                return sel

            orig.frontier = get_front
            try:
                it, n, nextz = orig.planned(R)(st, rule, z)
            finally:
                orig.frontier = frontier
            active = capture[0]
        elif method == "all":
            active = set(g.E)
            it, n, nextz = g.phase(st, rule, z)
        else:
            active, it, n, nextz = extra(st, rule, z, box, R, method)
        assert active
        phases.append(
            dict(
                active=sorted(active),
                counts={e: x.can for e, x in st.items()},
                length=n,
                box=box,
            )
        )
        return it, n, nextz

    ctrl.phase = schedule
    try:
        rec, z = a.execute(cp, R, draw, policy, 0.0, incremental, H=H, shadow=shadow)
    finally:
        ctrl.phase = g.phase
    rec["phases"] = phases
    return rec, z
