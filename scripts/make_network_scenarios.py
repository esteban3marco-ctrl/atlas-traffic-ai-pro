"""
Builds the multi-junction scenarios (needs SUMO's netconvert on the PATH):

    arteria4, arteria4_punta   4 signals in a row, 250 m apart, heavy east-west axis
    malla3x3, malla3x3_punta   3x3 grid of signals, 200 m apart
    malla2x4                   2x4 grid, 300 m apart: kept out of training, used only to test

Usage:  python scripts/make_network_scenarios.py
"""
import os
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulations")

VTYPES = """    <vType id="coche" accel="2.6" decel="4.5" sigma="0.5" length="5" maxSpeed="50" color="yellow"/>
    <vType id="moto" accel="4.0" decel="6.0" sigma="0.5" length="2.2" maxSpeed="60" color="blue"/>
    <vType id="bus" accel="1.2" decel="4.0" sigma="0.3" length="12" maxSpeed="30" color="green"/>
    <vType id="emergencia" accel="3.5" decel="5.0" sigma="0.2" length="6" maxSpeed="70" color="red" vClass="emergency"/>
"""


def build(name, rows, cols, spacing, row_flow, col_flow, turn_flow, edge_len=200):
    """row_flow / col_flow: (one way, the other way) in vehicles per hour."""
    folder = os.path.join(ROOT, name)
    os.makedirs(folder, exist_ok=True)

    def jid(r, c):
        return f"J{r}{c}"

    # Node grid with a ring of entry/exit nodes around it
    def node(r, c):
        if 0 <= r < rows and 0 <= c < cols:
            return jid(r, c)
        if r < 0:
            return f"S{c}"
        if r >= rows:
            return f"N{c}"
        return f"W{r}" if c < 0 else f"E{r}"

    def xy(r, c):
        x = c * spacing if 0 <= c < cols else (-edge_len if c < 0 else (cols - 1) * spacing + edge_len)
        y = r * spacing if 0 <= r < rows else (-edge_len if r < 0 else (rows - 1) * spacing + edge_len)
        return x, y

    nodes, edges = [], []
    cells = [(r, c) for r in range(-1, rows + 1) for c in range(-1, cols + 1)
             if (0 <= r < rows) or (0 <= c < cols)]
    for r, c in cells:
        x, y = xy(r, c)
        kind = ' type="traffic_light"' if (0 <= r < rows and 0 <= c < cols) else ""
        nodes.append(f'    <node id="{node(r, c)}" x="{x}" y="{y}"{kind}/>')
    present = set(cells)
    for r, c in cells:
        for dr, dc in ((0, 1), (1, 0)):
            other = (r + dr, c + dc)
            if other not in present:
                continue
            inner = lambda p: 0 <= p[0] < rows and 0 <= p[1] < cols
            if not (inner((r, c)) or inner(other)):
                continue
            a, b = node(r, c), node(*other)
            for src, dst in ((a, b), (b, a)):
                edges.append(f'    <edge id="{src}_{dst}" from="{src}" to="{dst}" numLanes="2" speed="13.89"/>')

    def path(points):
        names = [node(r, c) for r, c in points]
        return " ".join(f"{a}_{b}" for a, b in zip(names, names[1:]))

    routes, flows = [], []

    def add(rid, points, rate, vtype="coche"):
        if rate <= 0:
            return
        routes.append(f'    <route id="{rid}" edges="{path(points)}"/>')
        flows.append(f'    <flow id="f_{rid}" type="{vtype}" route="{rid}" begin="0" end="3600" '
                     f'vehsPerHour="{rate:.0f}" departLane="best"/>')

    for r in range(rows):
        east = [(r, c) for c in range(-1, cols + 1)]
        add(f"we{r}", east, row_flow[0])
        add(f"ew{r}", east[::-1], row_flow[1])
        add(f"we{r}_moto", east, row_flow[0] * 0.08, "moto")
    for c in range(cols):
        north = [(r, c) for r in range(-1, rows + 1)]
        add(f"sn{c}", north, col_flow[0])
        add(f"ns{c}", north[::-1], col_flow[1])
    # Turning traffic: enter from the west, leave to the south or to the north
    for r in range(rows):
        for c in range(cols):
            head = [(r, k) for k in range(-1, c + 1)]
            add(f"turn_r{r}{c}", head + [(k, c) for k in range(r - 1, -2, -1)], turn_flow)
            add(f"turn_l{r}{c}", head + [(k, c) for k in range(r + 1, rows + 1)], turn_flow * 0.5)
    mid = rows // 2
    routes.append(f'    <route id="emergencia_we" edges="{path([(mid, c) for c in range(-1, cols + 1)])}"/>')
    flows.append('    <flow id="f_emergencia" type="emergencia" route="emergencia_we" begin="120" '
                 'end="3600" period="600" departLane="best"/>')

    with open(os.path.join(folder, "nodes.nod.xml"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<nodes>\n' + "\n".join(nodes) + "\n</nodes>\n")
    with open(os.path.join(folder, "edges.edg.xml"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<edges>\n' + "\n".join(edges) + "\n</edges>\n")
    with open(os.path.join(folder, "traffic.rou.xml"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<routes>\n' + VTYPES + "\n".join(routes)
                + "\n" + "\n".join(flows) + "\n</routes>\n")
    with open(os.path.join(folder, "simulation.sumocfg"), "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<configuration>\n    <input>\n'
                '        <net-file value="intersection.net.xml"/>\n'
                '        <route-files value="traffic.rou.xml"/>\n    </input>\n    <time>\n'
                '        <begin value="0"/>\n        <end value="3600"/>\n    </time>\n</configuration>\n')
    subprocess.run(["netconvert", "-n", os.path.join(folder, "nodes.nod.xml"),
                    "-e", os.path.join(folder, "edges.edg.xml"),
                    "-o", os.path.join(folder, "intersection.net.xml"),
                    "--tls.default-type", "static", "--no-warnings", "true"], check=True)
    print("built", name)


if __name__ == "__main__":
    build("arteria4", 1, 4, 250, row_flow=(700, 600), col_flow=(250, 200), turn_flow=20)
    build("arteria4_punta", 1, 4, 250, row_flow=(1150, 950), col_flow=(380, 320), turn_flow=30)
    build("malla3x3", 3, 3, 200, row_flow=(450, 400), col_flow=(350, 300), turn_flow=15)
    build("malla3x3_punta", 3, 3, 200, row_flow=(800, 700), col_flow=(600, 520), turn_flow=20)
    # Never used in training: another shape, other distances, other volumes
    build("malla2x4", 2, 4, 300, row_flow=(650, 500), col_flow=(300, 420), turn_flow=25)
