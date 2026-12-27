"""Serve the teaching graph on loopback with a fixed set of search queries."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import perf_counter

from .experiment import ROOT, load_benchmark, run_one
from .llm import REL_LABELS


def search(kg, query, weights):
    """Execute the three sample methods with the paper's example seed."""
    started = perf_counter()
    methods = {}
    for name in ("BFS", "A*_GA", "MCTS"):
        result = run_one(
            name, kg, query, weights_ga=weights, classifier=None, seed=99
        )
        methods[name] = {
            "path": [kg.label(x) for x in result.path],
            "relations": [REL_LABELS.get(r, r) for r in result.relations],
            "expanded": result.expanded,
        }
    return {"methods": methods, "ms": round(1000 * (perf_counter() - started), 1)}


def main():
    """Expose only the demo document and three allowlisted queries."""
    kg, questions = load_benchmark()
    data = json.loads((ROOT / "results/experiment.json").read_text("utf-8"))
    samples = [x["qid"] for x in data["tree_samples"]]
    queries = {f"/run/{i}": next(q for q in questions if q.qid == key)
               for i, key in enumerate(samples)}
    weights = json.loads((ROOT / "results/summary.json").read_text("utf-8"))["ga_weights"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/demo.html"):
                content = (ROOT / "demo.html").read_bytes()
                mime = "text/html"
            elif self.path in queries:
                payload = search(kg, queries[self.path], weights)
                content = json.dumps(payload).encode()
                mime = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("http://127.0.0.1:8765/   Ctrl+C to exit", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
