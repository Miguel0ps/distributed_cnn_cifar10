import argparse
import os
import socket
import struct
import threading
import pickle
import pandas as pd
import torch
from model import SimpleCNN
import time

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
        self.lock = threading.Lock()
        self.ready_event = threading.Event()
        self.sock = None
        self.worker_times = {}  # Track timing per worker
        self.completed_workers = set()
        self.training_start_time = None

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
        input("Press ENTER to start asynchronous training...")

        self.training_start_time = time.time()

        config = {
            "num_workers": self.num_workers,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "data_dir": self.data_dir,
        }

        self.broadcast({"type": "START", "config": config, "weights": state_dict_to_cpu(self.model.state_dict())})

        # Wait for all workers to complete
        while len(self.completed_workers) < self.num_workers:
            time.sleep(1)  # Check every second

        training_end_time = time.time()
        total_training_time = training_end_time - self.training_start_time

        print(f"All workers completed. Total training time: {total_training_time:.2f}s")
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
                    # Send updated global weights back to worker
                    try:
                        with self.send_locks[rank]:
                            send_msg(client_sock, {
                                "type": "UPDATE",
                                "weights": state_dict_to_cpu(self.model.state_dict())
                            })
                    except Exception as exc:
                        print(f"Failed to send update to worker {rank}: {exc}")
                elif message.get("type") == "DONE":
                    self.handle_worker_completion(rank, message)
                    break
        finally:
            client_sock.close()

    def receive_weights(self, rank, message):
        with self.lock:
            # Immediately update the global model with the new weights
            current_weights = state_dict_to_cpu(self.model.state_dict())
            new_weights = message["weights"]

            # Simple averaging with current global weights and new worker weights
            updated_weights = {}
            for key in current_weights.keys():
                updated_weights[key] = (current_weights[key] + torch.tensor(new_weights[key])) / 2.0

            self.model.load_state_dict(updated_weights)

            epoch = message.get("epoch", 0)
            loss = float(message.get("loss", 0.0))
            accuracy = float(message.get("accuracy", 0.0))
            epoch_time = float(message.get("epoch_time", 0.0))

            # Store timing information
            if rank not in self.worker_times:
                self.worker_times[rank] = []
            self.worker_times[rank].append(epoch_time)

            self.history.append([epoch, rank, loss, accuracy, epoch_time])

            print(
                f"Received weights from worker {rank} epoch {epoch}: loss={loss:.4f}, acc={accuracy:.4f}, time={epoch_time:.2f}s"
            )

    def handle_worker_completion(self, rank, message):
        with self.lock:
            self.completed_workers.add(rank)
            epoch_times = message.get("epoch_times", [])
            total_training_time = float(message.get("total_training_time", 0.0))

            print(f"Worker {rank} completed training:")
            print(f"  Total time: {total_training_time:.2f}s")
            print(f"  Epoch times: {['.2f' for t in epoch_times]}")
            if epoch_times:
                print(f"  Average epoch time: {sum(epoch_times)/len(epoch_times):.2f}s")

    def broadcast(self, message):
        for rank, sock in list(self.client_sockets.items()):
            try:
                with self.send_locks[rank]:
                    send_msg(sock, message)
            except Exception as exc:
                print(f"Failed to send message to worker {rank}: {exc}")

    def save_csv(self):
        df_new = pd.DataFrame(self.history, columns=["epoch", "worker_rank", "loss", "accuracy", "epoch_time"])
        file_path = "training_log.csv"

        if os.path.exists(file_path):
            df_old = pd.read_csv(file_path)
            df = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df = df_new

        df.to_csv(file_path, index=False)


def parse_args():
    parser = argparse.ArgumentParser(description="Asynchronous parameter server for CIFAR-10 training")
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