"""Junta los json de benchmark.py en una sola tabla (metodos x escenarios)."""
import json
import sys

ORDER = ["ATLAS", "ATLAS coordinado", "ATLAS de un cruce", "Max pressure", "Webster", "Actuado",
         "Onda verde (tiempo fijo coordinado)", "Tiempo fijo 42 s",
         "Programa de la red (sin control)"]
ENGLISH = {"ATLAS": "ATLAS (Dueling Double DQN)",
           "ATLAS coordinado": "ATLAS, coordinated (sees its neighbours)",
           "ATLAS de un cruce": "ATLAS, single-junction model at every signal",
           "Max pressure": "Max pressure",
           "Webster": "Webster (fixed plan from counted flows)", "Actuado": "Actuated",
           "Onda verde (tiempo fijo coordinado)": "Green wave (coordinated fixed time)",
           "Tiempo fijo 42 s": "Fixed time, 42 s greens",
           "Programa de la red (sin control)": "Network's own fixed program"}


def load(paths):
    merged = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for scenario, methods in json.load(f)["results"].items():
                merged.setdefault(scenario, {}).update(methods)
    return merged


def table(results, english=False, key="espera_media_s"):
    scenarios = list(results)
    head = "Method" if english else "Metodo"
    lines = ["| " + head + " | " + " | ".join(scenarios) + " |",
             "|---|" + "---|" * len(scenarios)]
    for name in ORDER:
        if not any(name in results[sc] for sc in scenarios):
            continue
        cells = []
        for sc in scenarios:
            m = results[sc].get(name)
            if m is None:
                cells.append("-")
                continue
            best = min(v[key]["media"] for v in results[sc].values())
            text = f"{m[key]['media']:.1f} ± {m[key]['desv']:.1f}"
            cells.append(f"**{text}**" if abs(m[key]["media"] - best) < 1e-9 else text)
        lines.append("| " + (ENGLISH[name] if english else name) + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    english = "--en" in sys.argv
    key = "espera_p95_s" if "--p95" in sys.argv else "espera_media_s"
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    print(table(load(paths), english, key))
