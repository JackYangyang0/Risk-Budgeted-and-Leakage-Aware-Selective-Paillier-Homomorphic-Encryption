#!/usr/bin/env python3
"""Three-process TCP benchmark for selective Paillier routes.

Provider, scoring server, and decryptor are separate OS processes.  The
decryptor alone generates and holds the private key.  Traffic uses framed JSON
over loopback TCP.  This is a protocol prototype, not a TLS/WAN deployment.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import pickle
import platform
import secrets
import socket
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "proposed_attack" / "vendor"
if VENDOR.is_dir():
    sys.path.insert(0, str(VENDOR))

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

UINT64 = (1 << 64) - 1


def hex64(value: int) -> str:
    value = int(value)
    if not -(1 << 63) <= value < (1 << 63):
        raise OverflowError("route integer exceeds signed 64-bit range")
    return f"{value & UINT64:016x}"


def unhex64(value: str) -> int:
    num = int(value[-16:], 16)
    return num - (1 << 64) if num >= (1 << 63) else num


def recvall(sock: socket.socket, size: int) -> bytes:
    blocks = bytearray()
    while len(blocks) < size:
        chunk = sock.recv(size - len(blocks))
        if not chunk:
            raise ConnectionError("TCP peer closed mid-frame")
        blocks.extend(chunk)
    return bytes(blocks)


def send_obj(sock: socket.socket, obj: dict) -> int:
    payload = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    frame = struct.pack("!I", len(payload)) + payload
    sock.sendall(frame)
    return len(frame)


def recv_obj(sock: socket.socket) -> tuple[dict, int]:
    length = struct.unpack("!I", recvall(sock, 4))[0]
    if length > 10_000_000:
        raise ValueError("oversized frame")
    return json.loads(recvall(sock, length)), length + 4


def request(port: int, obj: dict) -> tuple[dict, int, int]:
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
        sock.settimeout(60)
        sent = send_obj(sock, obj)
        response, received = recv_obj(sock)
    if "error" in response:
        raise RuntimeError(response["error"])
    return response, sent, received


def decryptor_process(ready: mp.Queue, bits: int, sx: int, sw: int,
                      intercept: float, project_root: str):
    sys.path.insert(0, project_root)
    from ppcredit.paillier import PaillierKeypair

    try:
        keypair = PaillierKeypair.generate(bits=bits)
        pending: dict[str, int] = {}
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            ready.put({"port": listener.getsockname()[1], "n": str(keypair.public.n)})
            while True:
                conn, _ = listener.accept()
                with conn:
                    try:
                        msg, _ = recv_obj(conn)
                        cmd = msg["cmd"]
                        if cmd == "stop":
                            send_obj(conn, {"ok": True})
                            break
                        if cmd == "correction":
                            pending[msg["id"]] = unhex64(msg["q"])
                            send_obj(conn, {"ok": True})
                            continue
                        if cmd != "decrypt":
                            raise ValueError(f"unknown decryptor command: {cmd}")
                        t0 = time.perf_counter()
                        high_q = keypair.private.decrypt(int(msg["c"], 16))
                        correction = pending.pop(msg["id"], 0)
                        total_q = high_q + unhex64(msg["low"]) + correction
                        score = total_q / float(sx * sw) + intercept
                        decrypt_s = time.perf_counter() - t0
                        send_obj(conn, {"score": score, "decrypt_s": decrypt_s,
                                        "total_q": hex64(total_q)})
                    except Exception as exc:
                        send_obj(conn, {"error": repr(exc)})
    except Exception as exc:
        ready.put({"error": repr(exc)})


def server_process(ready: mp.Queue, decrypt_port: int, n: int, project_root: str):
    sys.path.insert(0, project_root)
    from ppcredit.paillier import PaillierPublicKey

    public = PaillierPublicKey(n=n, g=n + 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            ready.put({"port": listener.getsockname()[1]})
            while True:
                conn, _ = listener.accept()
                with conn:
                    try:
                        msg, _ = recv_obj(conn)
                        if msg["cmd"] == "stop":
                            send_obj(conn, {"ok": True})
                            break
                        if msg["cmd"] != "score":
                            raise ValueError("unknown server command")
                        t0 = time.perf_counter()
                        acc, low_q = 1, 0
                        for slot in msg["slots"]:
                            weight = unhex64(slot["a"])
                            if slot["t"] == "C":
                                term = public.scalar_mul(int(slot["v"], 16), weight)
                                acc = public.add(acc, term)
                            else:
                                low_q += weight * unhex64(slot["v"])
                        eval_s = time.perf_counter() - t0
                        t1 = time.perf_counter()
                        dec, dec_sent, dec_recv = request(decrypt_port, {
                            "cmd": "decrypt", "id": msg["id"],
                            "c": f"{acc:0{len(msg['slots'][0]['v'])}x}",
                            "low": hex64(low_q),
                        })
                        dec_rtt_s = time.perf_counter() - t1
                        send_obj(conn, {"score": dec["score"], "total_q": dec["total_q"],
                                        "eval_s": eval_s, "decrypt_s": dec["decrypt_s"],
                                        "server_decrypt_rtt_s": dec_rtt_s,
                                        "server_decrypt_bytes": dec_sent + dec_recv})
                    except Exception as exc:
                        send_obj(conn, {"error": repr(exc)})
    except Exception as exc:
        ready.put({"error": repr(exc)})


def random_weight(bound: int) -> int:
    value = 0
    while value == 0:
        value = secrets.randbelow(2 * bound + 1) - bound
    return value


def build_route(xq: np.ndarray, wq: np.ndarray, train_q: np.ndarray,
                mask: np.ndarray, mode: str, target_k: int, public,
                blind_bound: int, route_id: str):
    d = len(wq)
    cipher_chars = math.ceil(public.n2.bit_length() / 4)
    slots: list[dict] = []
    labels: list[bool] = []
    route_total = 0
    encrypted_real = int(mask.sum())
    if mode != "unpadded" and target_k < encrypted_real:
        raise ValueError("target encrypted width smaller than real mask")

    def add_slot(kind: str, x: int, weight: int, real: bool, j: int | None):
        nonlocal route_total
        if kind == "C":
            val = f"{public.encrypt(x):0{cipher_chars}x}"
        else:
            val = hex64(x).zfill(cipher_chars)
        slot = {"t": kind, "a": hex64(weight), "v": val}
        if j is not None:
            slot["j"] = f"{j:02x}"
        slots.append(slot)
        labels.append(real and kind == "C")
        route_total += int(x) * int(weight)

    for j in range(d):
        x = int(xq[j])
        weight = int(wq[j]) if mode != "padded_blind" else random_weight(blind_bound)
        add_slot("C" if mask[j] else "P", x, weight, True,
                 j if mode == "unpadded" else None)
    if mode != "unpadded":
        # W=d+K, K encrypted slots, and d plaintext slots for every mask.
        # Dummy values are sampled from training fields; real/dummy weights are
        # blinded in padded_blind and the decryptor removes their contribution.
        for kind, count in (("C", target_k - encrypted_real), ("P", encrypted_real)):
            for _ in range(count):
                row = secrets.randbelow(len(train_q))
                col = secrets.randbelow(d)
                x = int(train_q[row, col])
                add_slot(kind, x, random_weight(blind_bound), False, None)
        order = list(range(len(slots)))
        secrets.SystemRandom().shuffle(order)
        slots = [slots[int(i)] for i in order]
        labels = [labels[int(i)] for i in order]
    true_total = int(np.asarray(xq, dtype=object) @ np.asarray(wq, dtype=object))
    correction = true_total - route_total
    packet = {"cmd": "score", "id": route_id, "slots": slots}
    return packet, correction, true_total, labels


def summarize_attack(observations: list[dict], known_weights: set[int], seed: int):
    encrypted = [r for r in observations if r["kind"] == "C"]
    labels = np.array([int(r["real"]) for r in encrypted])
    if len(np.unique(labels)) < 2:
        return {"real_fraction": float(labels.mean()) if len(labels) else None,
                "weight_match_bacc": None, "rf_bacc": None}
    matched = np.array([int(r["weight"] in known_weights) for r in encrypted])
    match_bacc = float(balanced_accuracy_score(labels, matched))
    train = np.array([r["sample_index"] < r["train_cutoff"] for r in encrypted])
    features = np.array([[r["position"], r["weight"] / 1_000_000.0,
                          r["cipher_low16"], r["cipher_high16"]]
                         for r in encrypted], dtype=float)
    if len(np.unique(labels[train])) < 2 or len(np.unique(labels[~train])) < 2:
        rf_bacc = None
    else:
        clf = RandomForestClassifier(n_estimators=120, min_samples_leaf=5,
                                     random_state=seed, n_jobs=-1)
        clf.fit(features[train], labels[train])
        rf_bacc = float(balanced_accuracy_score(labels[~train], clf.predict(features[~train])))
    return {"real_fraction": float(labels.mean()),
            "weight_match_bacc": match_bacc, "rf_bacc": rf_bacc}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["german", "default", "both"], default="both")
    ap.add_argument("--project-root", type=Path,
                    default=HERE.parents[1] / "ppcredit_experiment_v3_1")
    ap.add_argument("--budgets", default="0.5,0.6")
    ap.add_argument("--padding-budget", type=float, default=None,
                    help="Set padded encrypted-slot count using this additional budget")
    ap.add_argument("--key-bits", default="1024,2048")
    ap.add_argument("--modes", default="unpadded,padded_raw,padded_blind")
    ap.add_argument("--n-records", type=int, default=30)
    ap.add_argument("--k-min", type=int, default=8)
    ap.add_argument("--eta", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--x-scale", type=int, default=1000)
    ap.add_argument("--w-scale", type=int, default=1000)
    ap.add_argument("--blind-bound", type=int, default=1_000_000)
    ap.add_argument("--bundle-cache-dir", type=Path, default=HERE / "cache")
    ap.add_argument("--output-dir", type=Path, default=HERE / "results")
    return ap.parse_args()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.n_records < 10:
        raise ValueError("Use at least 10 records for the held-out route classifier")
    if not (args.project_root / "ppcredit" / "data.py").is_file():
        raise FileNotFoundError(args.project_root)
    sys.path.insert(0, str(args.project_root.resolve()))
    from ppcredit.data import load_and_train
    from ppcredit.mask import estimate_feature_costs, optimize_budget_mask, InfeasiblePolicyError
    from ppcredit.paillier import PaillierPublicKey
    from ppcredit.risk import build_risk_profile
    from ppcredit.score import quantize

    budgets = [float(x) for x in args.budgets.split(",")]
    bits_list = [int(x) for x in args.key_bits.split(",")]
    modes = [x.strip() for x in args.modes.split(",")]
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= {
            "unpadded", "padded_raw", "padded_blind"}:
        raise ValueError("modes must be unique names from unpadded,padded_raw,padded_blind")
    datasets = ["german", "default"] if args.dataset == "both" else [args.dataset]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.bundle_cache_dir.mkdir(parents=True, exist_ok=True)
    detail_rows, summary_rows = [], []
    metadata = {"parameters": {k: str(v) if isinstance(v, Path) else v
                               for k, v in vars(args).items()},
                "runtime": {"python": platform.python_version(),
                            "numpy": np.__version__, "scipy": scipy.__version__,
                            "scikit_learn": sklearn.__version__},
                "datasets": {}}
    for dataset in datasets:
        print(f"Fitting {dataset}...", flush=True)
        cache_file = args.bundle_cache_dir / f"{dataset}_seed{args.seed}_test30.pkl"
        if cache_file.is_file():
            with cache_file.open("rb") as f:
                bundle = pickle.load(f)
        else:
            bundle = load_and_train(dataset, seed=args.seed)
            with cache_file.open("wb") as f:
                pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        risk = build_risk_profile(dataset, bundle.weights)
        costs = estimate_feature_costs(bundle.weights, w_scale=args.w_scale)
        Xq_test, wq = quantize(bundle.X_test, bundle.weights, args.x_scale, args.w_scale)
        Xq_train, _ = quantize(bundle.X_train, bundle.weights, args.x_scale, args.w_scale)
        masks = {}
        for budget in budgets:
            try:
                masks[budget] = optimize_budget_mask(
                    risk.R, costs, budget, risk.high_mask,
                    wq != 0, args.k_min, args.eta)
            except InfeasiblePolicyError as exc:
                print(f"Skipping {dataset} budget={budget}: {exc}", flush=True)
        if not masks:
            continue
        target_k = max(int(m.sum()) for m in masks.values())
        if args.padding_budget is not None:
            padding_mask = optimize_budget_mask(
                risk.R, costs, args.padding_budget, risk.high_mask,
                wq != 0, args.k_min, args.eta)
            target_k = max(target_k, int(padding_mask.sum()))
        n_records = min(args.n_records, len(Xq_test))
        if n_records < len(Xq_test):
            _, sample_indices = train_test_split(
                np.arange(len(Xq_test)), test_size=n_records,
                random_state=args.seed + 707, stratify=bundle.y_test)
        else:
            sample_indices = np.arange(len(Xq_test))
        metadata["datasets"][dataset] = {
            "n_train": len(Xq_train), "n_test": len(Xq_test),
            "n_records": n_records, "feature_count": len(wq),
            "target_encrypted_slots": target_k,
            "sample_indices": [int(i) for i in sample_indices],
            "masks": {str(k): v.astype(int).tolist() for k, v in masks.items()},
        }
        for bits in bits_list:
            dec_ready = mp.Queue()
            dec_proc = mp.Process(target=decryptor_process,
                args=(dec_ready, bits, args.x_scale, args.w_scale, bundle.intercept,
                      str(args.project_root.resolve())))
            dec_proc.start()
            dec_info = dec_ready.get(timeout=120)
            if "error" in dec_info:
                raise RuntimeError(dec_info["error"])
            dec_port = int(dec_info["port"])
            n = int(dec_info["n"])
            public = PaillierPublicKey(n=n, g=n + 1)
            srv_ready = mp.Queue()
            srv_proc = mp.Process(target=server_process,
                                  args=(srv_ready, dec_port, n,
                                        str(args.project_root.resolve())))
            srv_proc.start()
            srv_info = srv_ready.get(timeout=30)
            if "error" in srv_info:
                raise RuntimeError(srv_info["error"])
            server_port = int(srv_info["port"])
            try:
                pooled_observations = defaultdict(list)
                for budget, mask in masks.items():
                    for mode in modes:
                        group_rows, observations = [], []
                        for i in range(n_records):
                            route_id = f"{len(detail_rows):016x}"
                            t0 = time.perf_counter()
                            packet, correction, true_q, labels = build_route(
                                Xq_test[int(sample_indices[i])], wq, Xq_train,
                                mask, mode, target_k,
                                public, args.blind_bound, route_id)
                            provider_encrypt_s = time.perf_counter() - t0
                            t1 = time.perf_counter()
                            if mode == "unpadded":
                                if correction != 0:
                                    raise AssertionError("unpadded route needs a correction")
                                correction_sent = correction_ack = 0
                            else:
                                _, correction_sent, correction_ack = request(dec_port, {
                                    "cmd": "correction", "id": route_id,
                                    "q": hex64(correction)})
                            t2 = time.perf_counter()
                            response, route_sent, route_recv = request(server_port, packet)
                            route_rtt_s = time.perf_counter() - t2
                            end_to_end_s = time.perf_counter() - t1 + provider_encrypt_s
                            score_expected = true_q / float(args.x_scale * args.w_scale) + bundle.intercept
                            error = abs(response["score"] - score_expected)
                            if error > 1e-10 or unhex64(response["total_q"]) != true_q:
                                raise AssertionError(f"incorrect score {dataset} {mode} {budget} {i}: {error}")
                            encrypted_count = sum(s["t"] == "C" for s in packet["slots"])
                            row = {
                                "dataset": dataset, "key_bits": bits, "budget": budget,
                                "mode": mode, "record": i,
                                "real_encrypted": int(mask.sum()), "route_width": len(packet["slots"]),
                                "visible_encrypted": encrypted_count,
                                "provider_encrypt_s": provider_encrypt_s,
                                "correction_rtt_s": t2-t1,
                                "server_rtt_s": route_rtt_s,
                                "server_eval_s": response["eval_s"],
                                "decrypt_s": response["decrypt_s"],
                                "server_decrypt_rtt_s": response["server_decrypt_rtt_s"],
                                "end_to_end_s": end_to_end_s,
                                "provider_server_bytes": route_sent + route_recv,
                                "provider_decryptor_bytes": correction_sent + correction_ack,
                                "server_decryptor_bytes": response["server_decrypt_bytes"],
                                "total_wire_bytes": route_sent + route_recv + correction_sent + correction_ack + response["server_decrypt_bytes"],
                                "route_request_bytes": route_sent,
                                "abs_score_error": error,
                            }
                            detail_rows.append(row)
                            group_rows.append(row)
                            for pos, (slot, label) in enumerate(zip(packet["slots"], labels)):
                                if slot["t"] == "C":
                                    cipher = int(slot["v"], 16)
                                    observations.append({
                                        "kind": "C", "real": label,
                                        "sample_index": i, "train_cutoff": int(n_records*.7),
                                        "position": pos / len(packet["slots"]),
                                        "weight": unhex64(slot["a"]),
                                        "cipher_low16": (cipher & 65535)/65535,
                                        "cipher_high16": ((cipher >> (public.n2.bit_length()-16)) & 65535)/65535,
                                    })
                            pooled_observations[mode].extend(observations[-encrypted_count:])
                        keys = ["provider_encrypt_s", "correction_rtt_s", "server_rtt_s",
                                "server_eval_s", "decrypt_s", "server_decrypt_rtt_s",
                                "end_to_end_s", "provider_server_bytes",
                                "provider_decryptor_bytes", "server_decryptor_bytes",
                                "total_wire_bytes", "route_request_bytes", "abs_score_error"]
                        summary = {"dataset": dataset, "key_bits": bits, "budget": budget,
                                   "mode": mode, "n_records": n_records,
                                   "real_encrypted": int(mask.sum()),
                                   "route_width": group_rows[0]["route_width"],
                                   "visible_encrypted": group_rows[0]["visible_encrypted"]}
                        for key in keys:
                            summary[key+"_mean"] = float(np.mean([r[key] for r in group_rows]))
                            summary[key+"_p95"] = float(np.quantile([r[key] for r in group_rows], .95))
                        attack = summarize_attack(observations, set(map(int,wq)), args.seed)
                        summary.update(attack)
                        summary["request_length_variants"] = len(set(r["route_request_bytes"] for r in group_rows))
                        summary_rows.append(summary)
                        print(f"{dataset} {bits} budget={budget} {mode}: "
                              f"mean {summary['end_to_end_s_mean']*1000:.1f} ms; "
                              f"wire {summary['total_wire_bytes_mean']:.0f} B; "
                              f"request lengths {summary['request_length_variants']}", flush=True)
                for mode in modes:
                    pooled_attack = summarize_attack(
                        pooled_observations[mode], set(map(int, wq)), args.seed)
                    relevant_details = [r for r in detail_rows
                                        if r["dataset"] == dataset and r["key_bits"] == bits
                                        and r["mode"] == mode]
                    for row in summary_rows:
                        if row["dataset"] == dataset and row["key_bits"] == bits and row["mode"] == mode:
                            row["pooled_real_fraction"] = pooled_attack["real_fraction"]
                            row["pooled_weight_match_bacc"] = pooled_attack["weight_match_bacc"]
                            row["pooled_rf_bacc"] = pooled_attack["rf_bacc"]
                            row["cross_budget_request_length_variants"] = len(set(
                                r["route_request_bytes"] for r in relevant_details))
                            row["cross_budget_encrypted_count_variants"] = len(set(
                                r["visible_encrypted"] for r in relevant_details))
            finally:
                try:
                    request(server_port, {"cmd": "stop"})
                    request(dec_port, {"cmd": "stop"})
                finally:
                    srv_proc.join(timeout=10)
                    dec_proc.join(timeout=10)
                    if srv_proc.is_alive(): srv_proc.terminate()
                    if dec_proc.is_alive(): dec_proc.terminate()
    write_csv(args.output_dir / "request_details.csv", detail_rows)
    write_csv(args.output_dir / "summary.csv", summary_rows)
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(summary_rows)} groups to {args.output_dir}", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
