import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torch.multiprocessing import Process

# =========================================================================
# 1. CONFIGURATION 
# =========================================================================
BATCH_SIZE = 256     
EPOCHS = 5
LR = 0.001
MAX_SAMPLES = 10000  

# =========================================================================
# 2. MODEL 
# =========================================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

def get_dataset_and_loader(rank, world_size):
    transform = transforms.ToTensor()
    
    # 1. Download Full Data
    full_dataset = torchvision.datasets.MNIST(root='./data', train=True,
                                              download=False, transform=transform)

    # 2. CUT TO  SAMPLE SIZE
    subset_indices = range(MAX_SAMPLES)
    trainset = torch.utils.data.Subset(full_dataset, subset_indices)
    
    # 3. Distributed Sampling
    sampler = torch.utils.data.distributed.DistributedSampler(
        trainset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE,
                                              shuffle=False, num_workers=0,
                                              sampler=sampler)
    return trainloader, sampler

# =========================================================================
# 3. RING ALL-REDUCE LOGIC 
# =========================================================================
def ring_all_reduce(model, rank, world_size):
    if world_size == 1: return
    grads = [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
    if not grads: return
    flat_grads = torch.cat(grads)
    
    numel = flat_grads.numel()
    padding = 0
    if numel % world_size != 0:
        padding = world_size - (numel % world_size)
        flat_grads = torch.cat([flat_grads, torch.zeros(padding)])

    chunks = list(flat_grads.chunk(world_size))
    left = (rank - 1 + world_size) % world_size
    right = (rank + 1) % world_size

    # Phase 1: Scatter-Reduce
    send_idx = rank
    recv_idx = (rank - 1 + world_size) % world_size
    for _ in range(world_size - 1):
        send_tensor = chunks[send_idx]
        recv_tensor = torch.zeros_like(send_tensor)
        req = dist.isend(tensor=send_tensor, dst=right)
        dist.recv(tensor=recv_tensor, src=left)
        req.wait()
        chunks[recv_idx].add_(recv_tensor)
        send_idx = recv_idx
        recv_idx = (recv_idx - 1 + world_size) % world_size

    # Phase 2: All-Gather
    send_idx = (rank + 1) % world_size
    recv_idx = rank
    for _ in range(world_size - 1):
        send_tensor = chunks[send_idx]
        recv_tensor = torch.zeros_like(send_tensor)
        req = dist.isend(tensor=send_tensor, dst=right)
        dist.recv(tensor=recv_tensor, src=left)
        req.wait()
        chunks[recv_idx].copy_(recv_tensor)
        send_idx = recv_idx
        recv_idx = (recv_idx - 1 + world_size) % world_size

    dist_grads = torch.cat(chunks)
    dist_grads /= world_size
    if padding > 0: dist_grads = dist_grads[:-padding]

    offset = 0
    for param in model.parameters():
        if param.grad is not None:
            num = param.grad.numel()
            param.grad.copy_(dist_grads[offset : offset+num].view(param.grad.shape))
            offset += num

# =========================================================================
# 4. TRAINING LOOP 
# =========================================================================
def run_process(rank, world_size, return_dict):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    torch.manual_seed(0)
    
    model = SimpleCNN()
    trainloader, sampler = get_dataset_and_loader(rank, world_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    losses, accuracies, times = [], [], []

    if rank == 0:
        print(f"\n[Rank {rank}] Ring Setup: Left={(rank-1+world_size)%world_size} | Right={(rank+1)%world_size}")
        print(f"Starting training on {MAX_SAMPLES} samples (Batch={BATCH_SIZE})...")

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        sampler.set_epoch(epoch)
        
        running_loss, correct, total = 0.0, 0, 0
        for data in trainloader:
            inputs, labels = data
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            ring_all_reduce(model, rank, world_size) # Sync
            
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_time = time.time() - epoch_start
        epoch_loss = running_loss / total if total > 0 else 0
        epoch_acc = correct / total if total > 0 else 0

        losses.append(epoch_loss)
        accuracies.append(epoch_acc)
        times.append(epoch_time)

        if rank == 0:
            print(f"Epoch {epoch+1}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}, Time={epoch_time:.2f}s")

    dist.destroy_process_group()
    if rank == 0:
        return_dict['losses'] = losses
        return_dict['accuracies'] = accuracies
        return_dict['times'] = times

def plot_results(history, world_size):
    # Save raw data to JSON
    filename_json = f'ring_metrics_w{world_size}_10k.json'
    with open(filename_json, 'w') as f:
        json.dump(history, f)
    print(f"[Success] Metrics saved to '{filename_json}'")

    # Simple plot
    epochs = range(1, len(history['losses']) + 1)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1); plt.plot(epochs, history['losses'], 'o-'); plt.title('Loss')
    plt.subplot(1, 3, 2); plt.plot(epochs, history['accuracies'], 'g-o'); plt.title('Accuracy')
    plt.subplot(1, 3, 3); plt.bar(epochs, history['times'], color='orange'); plt.title('Time')
    plt.savefig(f'ring_metrics_w{world_size}.png')

if __name__ == "__main__":
    import argparse
    import multiprocessing
    parser = argparse.ArgumentParser()
    parser.add_argument("-world_size", type=int, default=2)
    args = parser.parse_args()

    torchvision.datasets.MNIST(root='./data', train=True, download=True)
    manager = multiprocessing.Manager()
    return_dict = manager.dict()
    
    processes = []
    for rank in range(args.world_size):
        p = Process(target=run_process, args=(rank, args.world_size, return_dict))
        p.start()
        processes.append(p)
    for p in processes: p.join()

    if len(return_dict) > 0:
        plot_results(dict(return_dict), args.world_size)