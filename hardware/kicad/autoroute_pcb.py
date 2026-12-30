"""Small two-layer grid router for the nets gen_pcb.py does not draw itself. Deterministic, no dependencies.

Written because the available freerouting-2.2.4.jar needs Java 25 and this Mac has Java 21.
Obstacles are kept as exact shapes and tested against a 0.1 mm grid; a net that is boxed in may cross routed nets at a
price, and whatever it crosses is ripped up and routed again.
Items: dict(net, layers, kind 'rect'|'seg', geometry, comp) in millimetres. KiCad's DRC is the judge of the result.
"""
import heapq
import math

G = 0.1
VIA_R, VIA_COST, SLACK = 0.25, 25, 0.02


def _dist(it, x, y):
    if it["kind"] == "rect":
        x0, y0, x1, y1 = it["g"]
        return math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))
    ax, ay, bx, by, w = it["g"]
    dx, dy = bx - ax, by - ay
    q = dx * dx + dy * dy
    u = 0 if q == 0 else max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / q))
    return max(0.0, math.hypot(x - ax - u * dx, y - ay - u * dy) - w / 2)


def _cells(it, grow, nx, ny):
    """Grid cells closer than grow to the item."""
    if it["kind"] == "rect":
        x0, y0, x1, y1 = it["g"]
    else:
        ax, ay, bx, by, w = it["g"]
        x0, x1, y0, y1 = min(ax, bx) - w / 2, max(ax, bx) + w / 2, min(ay, by) - w / 2, max(ay, by) + w / 2
    for j in range(max(0, int((y0 - grow) / G)), min(ny - 1, int((y1 + grow) / G) + 1) + 1):
        for i in range(max(0, int((x0 - grow) / G)), min(nx - 1, int((x1 + grow) / G) + 1) + 1):
            if _dist(it, i * G, j * G) < grow - 1e-6:
                yield i, j


class Grid:
    def __init__(self, w, h, items, width, blocked, clearance=lambda net: 0.15):
        self.nx, self.ny = int(w / G) + 1, int(h / G) + 1
        self.w, self.h, self.items, self.width, self.blocked, self.clr = w, h, items, width, blocked, clearance
        self.routed, self.history = {}, {}  # net -> items it added; cell -> price

    def maps(self, net):
        """(hard, soft) for tracks per layer and for vias. soft holds the routed nets that would be crossed."""
        nx, ny, hw = self.nx, self.ny, self.width(net) / 2
        hard = [bytearray(nx * ny) for _ in range(3)]
        soft = [{}, {}, {}]
        e1, e2 = 0.42 + hw, 0.42 + VIA_R
        for j in range(ny):
            for i in range(nx):
                x, y = i * G, j * G
                m = min(x, y, self.w - x, self.h - y)
                if m < e1:
                    hard[0][j * nx + i] = hard[1][j * nx + i] = 1
                if m < e2:
                    hard[2][j * nx + i] = 1
        for (x0, y0, x1, y1), layers in self.blocked(net):
            box = dict(kind="rect", g=(x0, y0, x1, y1))
            for la in layers:
                for i, j in _cells(box, hw, nx, ny):
                    hard[la][j * nx + i] = 1
            for i, j in _cells(box, VIA_R, nx, ny):
                hard[2][j * nx + i] = 1
        moving = [(it, n) for n, its in self.routed.items() if n != net for it in its]
        for it, owner in [(it, None) for it in self.items] + moving:
            own = it["net"] == net and net
            if not own:
                clr = max(self.clr(net), self.clr(it["net"]), it.get("clr", 0))
                for la in it["layers"]:
                    for i, j in _cells(it, hw + clr + SLACK, nx, ny):
                        if owner:
                            soft[la].setdefault(j * nx + i, set()).add(owner)
                        else:
                            hard[la][j * nx + i] = 1
            grow = VIA_R + (max(self.clr(net), self.clr(it["net"]), it.get("clr", 0)) + SLACK if not own else 0.05 if it.get("pad") else -9)
            if it.get("via"):
                # hole to hole; and for a signal via, far enough that two antipads leave ground between them
                grow = max(grow, (0.57 if it["net"] == "GND" else 1.16) - it["g"][4] / 2)
            for i, j in _cells(it, grow, nx, ny) if grow > 0 else ():
                if owner:
                    soft[2].setdefault(j * nx + i, set()).add(owner)
                else:
                    hard[2][j * nx + i] = 1
        return hard, soft

    def path(self, net, sources, targets, hard, soft, price):
        """A* from one set of (layer, cell) to another. Returns the cells, or None."""
        nx, goal = self.nx, set(targets)
        gx, gy = [c % nx for _, c in goal], [c // nx for _, c in goal]
        x0, x1, y0, y1 = min(gx), max(gx), min(gy), max(gy)

        def h(c):
            i, j = c % nx, c // nx
            a, b = max(x0 - i, 0, i - x1), max(y0 - j, 0, j - y1)
            return max(a, b) + 0.414 * min(a, b)
        steps = [(1, 1), (-1, 1), (nx, 1), (-nx, 1), (nx + 1, 1.414), (nx - 1, 1.414), (1 - nx, 1.414), (-1 - nx, 1.414)]
        cost, prev, heap = {}, {}, []
        for s in sorted(sources):
            cost[s] = 0
            heapq.heappush(heap, (h(s[1]), 0, s, 0))
        done = set()
        while heap:
            _, g, s, d0 = heapq.heappop(heap)
            if s in done:
                continue
            done.add(s)
            if s in goal:
                out = [s]
                while s in prev:
                    s = prev[s]
                    out.append(s)
                return out[::-1]
            la, c = s
            for d, w in steps:
                c2 = c + d
                if hard[la][c2]:
                    continue
                extra = 0
                if c2 in soft[la]:
                    if price is None:
                        continue
                    extra = price * len(soft[la][c2])
                n2, g2 = (la, c2), g + w + extra + self.history.get((la, c2), 0) + (0.3 if d0 and d != d0 else 0)
                if g2 < cost.get(n2, 1e9):
                    cost[n2], prev[n2] = g2, s
                    heapq.heappush(heap, (g2 + h(c2), g2, n2, d))
            if not hard[2][c] and not (price is None and c in soft[2]):
                n2 = (1 - la, c)
                g2 = g + VIA_COST + (price * len(soft[2][c]) if c in soft[2] else 0)
                if not hard[1 - la][c] and g2 < cost.get(n2, 1e9):
                    cost[n2], prev[n2] = g2, s
                    heapq.heappush(heap, (g2 + h(c), g2, n2, 0))
        return None

    def cells_of(self, its):
        out = set()
        for it in its:
            shrink = {**it, "g": tuple(it["g"])}
            for la in it["layers"]:
                for i, j in _cells(shrink, 0.001, self.nx, self.ny):
                    out.add((la, j * self.nx + i))
        return out

    def route(self, net, price):
        """Join every component of the net. Returns (new items, nets crossed) or None."""
        hard, soft = self.maps(net)
        groups = {}
        for it in self.items:
            if it["net"] == net:
                groups.setdefault(it["comp"], []).append(it)
        groups = [self.cells_of(g) for _, g in sorted(groups.items(), key=lambda kv: str(kv[0]))]
        groups = [{s for s in g if not hard[s[0]][s[1]]} or g for g in groups]
        for g in groups:  # a piece with no legal cell may still be entered; DRC has the last word
            for la, c in g:
                hard[la][c] = 0
        new, crossed, w = [], set(), self.width(net)
        while len(groups) > 1:
            src = groups.pop(0)
            p = self.path(net, src, set().union(*groups), hard, soft, price)
            if p is None:
                return None
            for la, c in p:
                crossed |= soft[la].get(c, set())
            for a, b in zip(p, p[1:]):
                if a[0] != b[0]:
                    crossed |= soft[2].get(a[1], set())
            new += self.items_from(net, p, w)
            k = next(i for i, g in enumerate(groups) if p[-1] in g)
            groups[k] = groups[k] | src | set(p)
        return new, crossed

    def items_from(self, net, p, w):
        out, nx = [], self.nx

        def xy(c):
            return round((c % nx) * G, 3), round((c // nx) * G, 3)
        i = 0
        while i < len(p) - 1:
            if p[i][0] != p[i + 1][0]:
                x, y = xy(p[i][1])
                out.append(dict(net=net, layers=(0, 1), kind="seg", g=(x, y, x, y, 2 * VIA_R), via=True))
                i += 1
                continue
            j, d = i + 1, p[i + 1][1] - p[i][1]
            while j + 1 < len(p) and p[j + 1][0] == p[i][0] and p[j + 1][1] - p[j][1] == d:
                j += 1
            out.append(dict(net=net, layers=(p[i][0],), kind="seg", g=(*xy(p[i][1]), *xy(p[j][1]), w)))
            i = j
        return out

    def run(self, nets, rounds=400):
        queue, tries = list(nets), {}
        while queue and rounds:
            rounds -= 1
            net = queue.pop(0)
            tries[net] = tries.get(net, 0) + 1
            got = self.route(net, None) or self.route(net, 6 + 4 * tries[net])
            if got is None:
                print("  cannot route", net)
                continue
            new, crossed = got
            for other in sorted(crossed):
                for it in self.routed.pop(other):  # make the fought-over ground dearer
                    for la in it["layers"]:
                        for i, j in _cells(it, 0.1, self.nx, self.ny):
                            key = (la, j * self.nx + i)
                            self.history[key] = self.history.get(key, 0) + 1.5
                queue.append(other)
            self.routed[net] = new
        left = queue + [n for n in nets if n not in self.routed and n not in queue]
        return self.routed, left


if __name__ == "__main__":  # self-check: two nets that must cross need a via; a pad row must be avoided
    pad = [dict(net=n, layers=(0,), kind="rect", g=(x - .2, y - .2, x + .2, y + .2), comp=k, pad=True)
           for n, x, y, k in (("A", 0.7, 5, 0), ("A", 9.3, 5, 1), ("B", 5, 0.7, 0), ("B", 5, 9.3, 1), ("C", 5, 5, 0))]
    got, left = Grid(10, 10, pad, lambda n: 0.2, lambda n: []).run(["A", "B"])
    segs = [i for v in got.values() for i in v]
    assert not left and any(i.get("via") for i in segs)
    for a in segs:
        for o in segs + pad:
            if a["net"] != o["net"] and set(a["layers"]) & set(o["layers"]):
                x0, y0, x1, y1, w = a["g"]
                assert min(_dist(o, x0 + (x1 - x0) * t / 50, y0 + (y1 - y0) * t / 50) for t in range(51)) >= w / 2 + 0.15
    print("self-check passed")
