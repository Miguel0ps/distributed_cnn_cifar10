# Parameter Server definition
import torch
import torch.optim as optim
import pandas as pd
import os

from model import SimpleCNN

class ParameterServer:
    def __init__(self, num_workers):
        self.model = SimpleCNN()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.grad_buffer = []
        self.num_workers = num_workers
        self.history = []

    def apply_gradients(self, grads, loss, correct, total):
        self.grad_buffer.append(grads)

        if len(self.grad_buffer) == self.num_workers:
            avg_grads = []
            for layer in zip(*self.grad_buffer):
                avg_grads.append(torch.stack(layer).mean(0))

            for param, grad in zip(self.model.parameters(), avg_grads):
                param.grad = grad

            self.optimizer.step()
            self.optimizer.zero_grad()
            self.grad_buffer = []

            acc = correct / total
            print(f"Loss: {loss:.4f}, Acc: {acc:.4f}")

            self.history.append([loss, acc])
            self.save_csv()

    def get_weights(self):
        return self.model.state_dict()

    def save_csv(self):
        df_new = pd.DataFrame(self.history, columns=["loss", "accuracy"])

        if os.path.exists("training_log.csv"):
            df_old = pd.read_csv("training_log.csv")
            df = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df = df_new

        df.to_csv("training_log.csv", index=False)