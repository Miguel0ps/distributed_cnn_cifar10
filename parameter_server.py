import argparse
import os
import socket
import struct
import threading
import pickle
import pandas as pd
import torch
from model import SimpleCNN

HEADER_SIZE = 8


def send_msg(sock, message):
    payload = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    length = struct.pack(">Q", len(payload))
    sock.sendall(length + payload)


def recvall(sock, n):
    data = b""
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data += packet
    return data


def recv_msg(sock):
    raw_len = recvall(sock, HEADER_SIZE)
    if raw_len is None:
        return None
    msg_len = struct.unpack(">Q", raw_len)[0]
    return pickle.loads(recvall(sock, msg_len))


def state_dict_to_cpu(state_dict):
    return {k: v.cpu() for k, v in state_dict.items()}


def average_state_dicts(state_dicts):
    avg = {}
    for key in state_dicts[0].keys():
        stacked = torch.stack([sd[key].float() for sd in state_dicts], dim=0)
        avg[key] = stacked.mean(dim=0)
    return avg


class ParameterServer:
    def __init__(self, num_workers, host, port, epochs, batch_size, learning_rate, data_dir):
        self.num_workers = num_workers
        self.host = host
        self.port = port
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.data_dir = data_dir
        self.model = SimpleCNN()
        self.history = []
        self.ready_workers = set()
        self.client_sockets = {}
        self.send_locks = {}
        self.weights_buffer = {}
        self.metrics_buffer = {}
        self.lock = threading.Lock()
        self.ready_event = threading.Event()
        self.weights_event = threading.Event()
        self.sock = None

    def start(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((self.host, self.port))
        self.sock.listen(self.num_workers)

        print(f"Parameter server listening on {self.host}:{self.port}")
        print(f"Waiting for {self.num_workers} worker(s) to connect...")

        accept_thread = threading.Thread(target=self.accept_loop, daemon=True)
        accept_thread.start()

        self.ready_event.wait()
        print("All workers connected.")
        input("Press ENTER to start synchronous training...")

        config = {
            "num_workers": self.num_workers,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "data_dir": self.data_dir,
        }

        self.broadcast({"type": "START", "config": config, "weights": state_dict_to_cpu(self.model.state_dict())})

        for epoch in range(1, self.epochs + 1):
            self.wait_for_epoch_weights(epoch)
            self.aggregate_weights(epoch)
            self.broadcast(
                {
                    "type": "UPDATE",
                    "weights": state_dict_to_cpu(self.model.state_dict()),
                    "epoch": epoch,
                    "metrics": self.average_metrics(),
                }
            )

        self.broadcast({"type": "STOP"})
        self.save_csv()
        print("Training complete. Saved training_log.csv.")

    def accept_loop(self):
        while len(self.client_sockets) < self.num_workers:
            client_sock, client_addr = self.sock.accept()
            handler = threading.Thread(target=self.handle_worker, args=(client_sock,), daemon=True)
            handler.start()

    def handle_worker(self, client_sock):
        try:
            message = recv_msg(client_sock)
            if message is None or message.get("type") != "READY":
                client_sock.close()
                return

            rank = int(message.get("rank", -1))
            with self.lock:
                if rank < 0 or rank in self.client_sockets:
                    client_sock.close()
                    return
                self.client_sockets[rank] = client_sock
                self.send_locks[rank] = threading.Lock()
                self.ready_workers.add(rank)
                print(f"Worker {rank} connected.")

                if len(self.ready_workers) == self.num_workers:
                    self.ready_event.set()

            while True:
                message = recv_msg(client_sock)
                if message is None:
                    break
                if message.get("type") == "WEIGHTS":
                    self.receive_weights(rank, message)
                elif message.get("type") == "DONE":
                    print(f"Worker {rank} finished.")
                    break
        finally:
            client_sock.close()

    def receive_weights(self, rank, message):
        with self.lock:
            self.weights_buffer[rank] = message["weights"]
            self.metrics_buffer[rank] = {
                "loss": float(message.get("loss", 0.0)),
                "accuracy": float(message.get("accuracy", 0.0)),
            }
            if len(self.weights_buffer) == self.num_workers:
                self.weights_event.set()

    def wait_for_epoch_weights(self, epoch):
        self.weights_event = threading.Event()
        print(f"Waiting for weights from all workers for epoch {epoch}...")
        self.weights_event.wait()

    def aggregate_weights(self, epoch):
        with self.lock:
            gathered = [self.weights_buffer[rank] for rank in sorted(self.weights_buffer.keys())]
            averaged = average_state_dicts(gathered)
            self.model.load_state_dict(averaged)
            metrics = self.average_metrics()
            self.history.append([epoch, metrics["loss"], metrics["accuracy"]])
            self.weights_buffer.clear()
            self.metrics_buffer.clear()

            print(
                f"Epoch {epoch} synchronized: avg_loss={metrics['loss']:.4f}, avg_acc={metrics['accuracy']:.4f}"
            )

    def average_metrics(self):
        losses = [m["loss"] for m in self.metrics_buffer.values()]
        accuracies = [m["accuracy"] for m in self.metrics_buffer.values()]
        return {
            "loss": sum(losses) / len(losses) if losses else 0.0,
            "accuracy": sum(accuracies) / len(accuracies) if accuracies else 0.0,
        }

    def broadcast(self, message):
        for rank, sock in list(self.client_sockets.items()):
            try:
                with self.send_locks[rank]:
                    send_msg(sock, message)
            except Exception as exc:
                print(f"Failed to send message to worker {rank}: {exc}")

    def save_csv(self):
        df_new = pd.DataFrame(self.history, columns=["epoch", "loss", "accuracy"])
        file_path = "training_log.csv"

        if os.path.exists(file_path):
            df_old = pd.read_csv(file_path)
            df = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df = df_new

        df.to_csv(file_path, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Synchronous parameter server for CIFAR-10 training")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=0.01)
    parser.add_argument("--data_dir", type=str, default="./data")
    return parser.parse_args()


def main():
    args = parse_args()
    server = ParameterServer(
        num_workers=args.num_workers,
        host=args.host,
        port=args.port,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        data_dir=args.data_dir,
    )
    server.start()


if __name__ == "__main__":
    main()