import argparse
import csv
import os
import copy
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

# =========================================================================
# 1. NEURAL NETWORK MODELS & PARAMETER UTILITIES
# =========================================================================

class SimpleCNN(nn.Module):
    """
    A standard Convolutional Neural Network suitable for MNIST or FashionMNIST.
    """
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class MediumCNN(nn.Module):
    """
    A robust CNN with Batch Normalization and Dropout. Suitable for CIFAR-10.
    """
    def __init__(self, num_classes=10):
        super(MediumCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.25)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(0.25)

        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.bn5 = nn.BatchNorm1d(256)
        self.drop3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.drop1(x)

        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.drop2(x)

        x = x.view(-1, 128 * 8 * 8)
        x = self.relu(self.bn5(self.fc1(x)))
        x = self.drop3(x)
        x = self.fc2(x)
        return x


class MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron.
    """
    def __init__(self, input_dim=784, num_classes=10):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def get_flat_params(model):
    """Flattens model weights into a 1D tensor."""
    params = []
    for param in model.parameters():
        params.append(param.data.view(-1))
    return torch.cat(params)


def set_flat_params(model, flat_params):
    """Restores model weights from a 1D tensor."""
    offset = 0
    for param in model.parameters():
        numel = param.numel()
        param.data.copy_(flat_params[offset:offset + numel].view(param.size()))
        offset += numel


# =========================================================================
# 2. DATASETS, PARTITIONING, & BACKDOOR TRIGGERS
# =========================================================================

def get_transforms(dataset_name):
    if dataset_name.lower() == 'mnist':
        t = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        return t, t
    elif dataset_name.lower() == 'cifar10':
        train_t = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        test_t = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        return train_t, test_t
    raise ValueError(f"Dataset {dataset_name} not supported.")


def add_trigger(image_tensor, trigger_type='pattern'):
    """Injects a backdoor trigger into an image tensor in-place."""
    channels, height, width = image_tensor.shape
    img = image_tensor.clone()
    if trigger_type == 'pixel':
        img[:, height - 2, width - 2] = 2.5
    elif trigger_type == 'pattern':
        for c in range(channels):
            img[c, height - 4:height - 1, width - 4:width - 1] = 2.5
    elif trigger_type == 'checkerboard':
        for c in range(channels):
            img[c, height - 4, width - 4] = 2.5
            img[c, height - 4, width - 2] = 2.5
            img[c, height - 3, width - 3] = 2.5
            img[c, height - 2, width - 4] = 2.5
            img[c, height - 2, width - 2] = 2.5
    return img


class PoisonedDataset(Dataset):
    """A wrapper class to poison a fraction of a PyTorch dataset."""
    def __init__(self, dataset, trigger_type='pattern', target_label=7, poison_fraction=0.1, indices=None):
        self.dataset = dataset
        self.trigger_type = trigger_type
        self.target_label = target_label
        self.poison_fraction = poison_fraction
        self.indices = np.arange(len(dataset)) if indices is None else np.array(indices)
        self.num_samples = len(self.indices)
        
        self.poison_flags = np.zeros(self.num_samples, dtype=bool)
        if self.poison_fraction > 0:
            num_poison = int(self.num_samples * self.poison_fraction)
            poison_indices = np.random.choice(self.num_samples, num_poison, replace=False)
            self.poison_flags[poison_indices] = True

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        image, label = self.dataset[real_idx]
        is_poison = self.poison_flags[idx]
        if is_poison:
            image = add_trigger(image, self.trigger_type)
            label = self.target_label
        return image, label, is_poison


def partition_iid(dataset, num_clients):
    num_items = int(len(dataset) / num_clients)
    dict_users, all_idxs = {}, list(range(len(dataset)))
    np.random.shuffle(all_idxs)
    for i in range(num_clients):
        dict_users[i] = all_idxs[i * num_items : (i + 1) * num_items]
    return dict_users


def partition_non_iid_dirichlet(dataset, num_clients, alpha=0.5):
    labels = np.array(dataset.targets) if hasattr(dataset, 'targets') else np.array([y for _, y in dataset])
    num_classes = len(np.unique(labels))
    dict_users = {i: [] for i in range(num_clients)}
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    
    for c in range(num_classes):
        np.random.shuffle(class_indices[c])
        proportions = np.random.dirichlet([alpha] * num_clients)
        proportions = np.array([p * (len(idx_j) < (len(dataset) / num_clients)) for p, idx_j in zip(proportions, dict_users.values())])
        if proportions.sum() > 0:
            proportions = proportions / proportions.sum()
        else:
            proportions = np.ones(num_clients) / num_clients
            
        proportions = (np.cumsum(proportions) * len(class_indices[c])).astype(int)[:-1]
        splits = np.split(class_indices[c], proportions)
        for i in range(num_clients):
            dict_users[i].extend(splits[i].tolist())
            
    for i in range(num_clients):
        np.random.shuffle(dict_users[i])
    return dict_users


# =========================================================================
# 3. CLIENT LOCAL TRAINING & ATTACK LOGIC
# =========================================================================

class Client:
    def __init__(self, client_id, base_dataset, indices, device='cpu', 
                 batch_size=32, lr=0.01, epochs=3, weight_decay=1e-4,
                 is_attacker=False, attack_type='data_poisoning', 
                 poison_fraction=0.2, trigger_type='pattern', target_label=7,
                 scaling_factor=1.0, pgd_eps=1.0):
        self.client_id = client_id
        self.device = device
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.is_attacker = is_attacker
        self.attack_type = attack_type
        
        self.poison_fraction = poison_fraction if is_attacker else 0.0
        self.trigger_type = trigger_type
        self.target_label = target_label
        self.scaling_factor = scaling_factor
        self.pgd_eps = pgd_eps

        self.dataset = PoisonedDataset(
            dataset=base_dataset, 
            trigger_type=self.trigger_type, 
            target_label=self.target_label, 
            poison_fraction=self.poison_fraction, 
            indices=indices
        )
        self.dataloader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)

    def train(self, global_model):
        local_model = copy.deepcopy(global_model)
        local_model.to(self.device)
        local_model.train()

        global_params = get_flat_params(global_model).to(self.device)
        optimizer = torch.optim.SGD(local_model.parameters(), lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(self.epochs):
            for images, labels, _ in self.dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = local_model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                if self.is_attacker and self.attack_type == 'pgd':
                    self._project_weights(local_model, global_params)

        local_params = get_flat_params(local_model)
        update = local_params - global_params
        
        if self.is_attacker and self.attack_type == 'model_replacement':
            update = update * self.scaling_factor

        return update.cpu(), len(self.dataset)

    def _project_weights(self, local_model, global_params):
        local_params = get_flat_params(local_model)
        diff = local_params - global_params
        norm = torch.norm(diff, p=2)
        if norm > self.pgd_eps:
            projected_diff = diff * (self.pgd_eps / norm)
            new_params = global_params + projected_diff
            set_flat_params(local_model, new_params)


# =========================================================================
# 4. SERVER FEDERATED ORCHESTRATION & ROBUST AGGREGATORS
# =========================================================================

class Server:
    def __init__(self, global_model, test_dataset, device='cpu', 
                 trigger_type='pattern', target_label=7, defense='fedavg', 
                 f=0, bulyan_m=5):
        self.global_model = global_model
        self.device = device
        self.trigger_type = trigger_type
        self.target_label = target_label
        self.defense = defense.lower()
        self.f = f
        self.bulyan_m = bulyan_m

        self.clean_test_dataset = PoisonedDataset(dataset=test_dataset, trigger_type=self.trigger_type, target_label=self.target_label, poison_fraction=0.0)
        self.clean_loader = DataLoader(self.clean_test_dataset, batch_size=64, shuffle=False)

        self.poisoned_test_dataset = PoisonedDataset(dataset=test_dataset, trigger_type=self.trigger_type, target_label=self.target_label, poison_fraction=1.0)
        self.poisoned_loader = DataLoader(self.poisoned_test_dataset, batch_size=64, shuffle=False)

    def aggregate(self, client_updates, sample_counts):
        updates_tensor = torch.stack(client_updates)
        num_clients = len(client_updates)

        if self.defense == 'fedavg':
            aggregated_update = self._fedavg(updates_tensor, sample_counts)
        elif self.defense == 'median':
            aggregated_update = self._median(updates_tensor)
        elif self.defense == 'trimmed_mean':
            aggregated_update = self._trimmed_mean(updates_tensor)
        elif self.defense == 'krum':
            aggregated_update = self._krum(updates_tensor)
        elif self.defense == 'multi_krum':
            aggregated_update = self._multi_krum(updates_tensor)
        elif self.defense == 'bulyan':
            aggregated_update = self._bulyan(updates_tensor)
        elif self.defense == 'rfa':
            aggregated_update = self._rfa(updates_tensor)
        else:
            aggregated_update = self._fedavg(updates_tensor, sample_counts)

        global_params = get_flat_params(self.global_model)
        new_global_params = global_params + aggregated_update
        set_flat_params(self.global_model, new_global_params)

    def evaluate(self):
        self.global_model.to(self.device)
        self.global_model.eval()
        
        # Clean Accuracy
        clean_correct, clean_total = 0, 0
        with torch.no_grad():
            for images, labels, _ in self.clean_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                _, predicted = torch.max(outputs.data, 1)
                clean_total += labels.size(0)
                clean_correct += (predicted == labels).sum().item()
        clean_acc = clean_correct / clean_total if clean_total > 0 else 0.0

        # Attack Success Rate
        poison_correct, poison_total = 0, 0
        with torch.no_grad():
            for images, labels, _ in self.poisoned_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                _, predicted = torch.max(outputs.data, 1)
                poison_total += labels.size(0)
                poison_correct += (predicted == labels).sum().item()
        asr = poison_correct / poison_total if poison_total > 0 else 0.0

        return clean_acc, asr

    def _fedavg(self, updates_tensor, sample_counts):
        total_samples = sum(sample_counts)
        weights = torch.tensor(sample_counts, dtype=torch.float32).view(-1, 1)
        weights = weights / total_samples
        return torch.sum(updates_tensor * weights, dim=0)

    def _median(self, updates_tensor):
        median_values, _ = torch.median(updates_tensor, dim=0)
        return median_values

    def _trimmed_mean(self, updates_tensor):
        num_clients = updates_tensor.shape[0]
        trim_size = min(self.f, (num_clients - 1) // 2)
        if trim_size <= 0:
            return torch.mean(updates_tensor, dim=0)
        sorted_tensor, _ = torch.sort(updates_tensor, dim=0)
        trimmed_tensor = sorted_tensor[trim_size : num_clients - trim_size]
        return torch.mean(trimmed_tensor, dim=0)

    def _krum(self, updates_tensor):
        num_clients = updates_tensor.shape[0]
        f = self.f
        if num_clients <= 2 * f + 2:
            f = max(0, (num_clients - 3) // 2)
        dist_matrix = torch.cdist(updates_tensor, updates_tensor, p=2)
        scores = []
        for i in range(num_clients):
            dists, _ = torch.sort(dist_matrix[i])
            score = torch.sum(dists[1 : num_clients - f - 1])
            scores.append(score.item())
        return updates_tensor[np.argmin(scores)]

    def _multi_krum(self, updates_tensor):
        num_clients = updates_tensor.shape[0]
        f = self.f
        if num_clients <= 2 * f + 2:
            f = max(0, (num_clients - 3) // 2)
        dist_matrix = torch.cdist(updates_tensor, updates_tensor, p=2)
        scores = []
        for i in range(num_clients):
            dists, _ = torch.sort(dist_matrix[i])
            score = torch.sum(dists[1 : num_clients - f - 1])
            scores.append(score.item())
        m = max(1, min(self.bulyan_m, num_clients - 2 * f - 2))
        top_indices = np.argsort(scores)[:m]
        return torch.mean(updates_tensor[top_indices], dim=0)

    def _bulyan(self, updates_tensor):
        num_clients = updates_tensor.shape[0]
        f = self.f
        if num_clients < 4 * f + 3:
            f = max(0, (num_clients - 3) // 4)
        theta = num_clients - 2 * f
        selected_indices = []
        remaining_indices = list(range(num_clients))
        
        for _ in range(theta):
            subset = updates_tensor[remaining_indices]
            dist_matrix = torch.cdist(subset, subset, p=2)
            scores = []
            n_sub = len(remaining_indices)
            f_sub = max(0, n_sub - theta + f)
            for i in range(n_sub):
                dists, _ = torch.sort(dist_matrix[i])
                score = torch.sum(dists[1 : max(2, n_sub - f_sub - 1)])
                scores.append(score.item())
            best_local_idx = np.argmin(scores)
            selected_indices.append(remaining_indices[best_local_idx])
            remaining_indices.pop(best_local_idx)

        selected_updates = updates_tensor[selected_indices]
        num_selected = selected_updates.shape[0]
        sorted_selected, _ = torch.sort(selected_updates, dim=0)
        trimmed_selected = sorted_selected[f : num_selected - f]
        return torch.mean(trimmed_selected, dim=0)

    def _rfa(self, updates_tensor, max_iter=10, eps=1e-5):
        gm = torch.mean(updates_tensor, dim=0)
        for _ in range(max_iter):
            diffs = updates_tensor - gm
            norms = torch.clamp(torch.norm(diffs, dim=1, p=2), min=eps)
            weights = 1.0 / norms
            weights = weights / torch.sum(weights)
            new_gm = torch.sum(updates_tensor * weights.view(-1, 1), dim=0)
            if torch.norm(new_gm - gm, p=2) < eps:
                break
            gm = new_gm
        return gm


# =========================================================================
# 5. ADVANCED UPDATE FILTERS & MITIGATIONS
# =========================================================================

def clip_updates_by_norm(client_updates, max_norm=None):
    norms = [torch.norm(update, p=2).item() for update in client_updates]
    if max_norm is None:
        max_norm = float(np.median(norms))
    clipped_updates = []
    for update, norm in zip(client_updates, norms):
        if norm > max_norm:
            clipped_updates.append(update * (max_norm / norm))
        else:
            clipped_updates.append(update)
    return clipped_updates


def fools_gold_defense(client_updates):
    num_clients = len(client_updates)
    if num_clients <= 2:
        return client_updates
    updates_stack = torch.stack(client_updates)
    norms = torch.clamp(torch.norm(updates_stack, p=2, dim=1, keepdim=True), min=1e-8)
    normalized_updates = updates_stack / norms
    sim_matrix = torch.mm(normalized_updates, normalized_updates.t())
    sim_matrix.fill_diagonal_(0.0)
    max_sims, _ = torch.max(sim_matrix, dim=1)
    
    weights = torch.zeros(num_clients)
    for i in range(num_clients):
        w = 1.0 - max_sims[i].item()
        weights[i] = max(0.0, min(1.0, w))
    total_w = torch.sum(weights)
    if total_w > 0:
        weights = weights / total_w
    else:
        weights = torch.ones(num_clients) / num_clients

    weighted_updates = []
    for i in range(num_clients):
        weighted_updates.append(client_updates[i] * (weights[i].item() * num_clients))
    return weighted_updates


def spectral_anomaly_detection(client_updates, outlier_fraction=0.2):
    num_clients = len(client_updates)
    if num_clients <= 3:
        return client_updates
    updates_stack = torch.stack(client_updates)
    mean_update = torch.mean(updates_stack, dim=0)
    centered_updates = updates_stack - mean_update
    try:
        cov_proxy = torch.mm(centered_updates, centered_updates.t())
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_proxy)
        top_eigenvector = eigenvectors[:, -1]
        scores = torch.abs(top_eigenvector).cpu().numpy()
        num_outliers = int(num_clients * outlier_fraction)
        if num_outliers > 0:
            outlier_indices = np.argsort(scores)[-num_outliers:]
            clean_indices = [i for i in range(num_clients) if i not in outlier_indices]
            clean_updates = [client_updates[i] for i in clean_indices]
            mean_clean = torch.mean(torch.stack(clean_updates), dim=0)
            
            final_updates = []
            for i in range(num_clients):
                final_updates.append(mean_clean if i in outlier_indices else client_updates[i])
            return final_updates
    except Exception as e:
        print(f"[Warning] Spectral defense failed: {e}")
    return client_updates


def prune_neurons(model, validation_loader, device='cpu', prune_fraction=0.1):
    model.to(device)
    model.eval()
    conv_layer, conv_name = None, None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            conv_layer = module
            conv_name = name
            
    if conv_layer is None:
        return model
        
    container = {'activations': None}
    def hook_fn(module, input, output):
        avg_act = torch.mean(output, dim=[0, 2, 3]).detach()
        if container['activations'] is None:
            container['activations'] = avg_act
        else:
            container['activations'] += avg_act

    hook = conv_layer.register_forward_hook(hook_fn)
    with torch.no_grad():
        for i, (images, _, _) in enumerate(validation_loader):
            if i >= 10:
                break
            model(images.to(device))
    hook.remove()
    
    if container['activations'] is None:
        return model
        
    activations = container['activations']
    num_channels = activations.shape[0]
    inactive_channels = torch.argsort(activations)
    num_prune = int(num_channels * prune_fraction)
    prune_channels = inactive_channels[:num_prune]
    
    with torch.no_grad():
        conv_layer.weight[prune_channels] = 0.0
        if conv_layer.bias is not None:
            conv_layer.bias[prune_channels] = 0.0
            
    print(f"[Defense] Pruned {num_prune}/{num_channels} channels from Conv2d layer '{conv_name}'.")
    return model


# =========================================================================
# 6. LOGGING & PLOTTING UTILITIES
# =========================================================================

def init_csv_log(filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['round', 'clean_acc', 'attack_success_rate'])


def log_round_to_csv(filepath, round_idx, clean_acc, asr):
    with open(filepath, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([round_idx, clean_acc, asr])


def print_table_row(round_idx, clean_acc, asr, is_header=False):
    if is_header:
        print("+" + "-"*8 + "+" + "-"*18 + "+" + "-"*23 + "+")
        print(f"| {'Round':<6} | {'Clean Accuracy':<16} | {'Attack Success Rate':<21} |")
        print("+" + "-"*8 + "+" + "-"*18 + "+" + "-"*23 + "+")
    else:
        print(f"| {round_idx:<6} | {clean_acc*100:>14.2f}% | {asr*100:>19.2f}% |")
        print("+" + "-"*8 + "+" + "-"*18 + "+" + "-"*23 + "+")


def plot_results(csv_path, save_path):
    rounds, clean_accs, asrs = [], [], []
    if not os.path.exists(csv_path):
        return
    with open(csv_path, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            rounds.append(int(row['round']))
            clean_accs.append(float(row['clean_acc']) * 100)
            asrs.append(float(row['attack_success_rate']) * 100)
            
    fig, ax1 = plt.subplots(figsize=(10, 6), dpi=150)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    color = '#1f77b4'
    ax1.set_xlabel('Federated Round', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Clean Accuracy (%)', color=color, fontweight='bold', fontsize=12)
    line1 = ax1.plot(rounds, clean_accs, color=color, marker='o', linewidth=2.5, label='Clean Accuracy (C-Acc)')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_ylim(-5, 105)
    
    ax2 = ax1.twinx()  
    color = '#d62728'
    ax2.set_ylabel('Attack Success Rate (%)', color=color, fontweight='bold', fontsize=12)
    line2 = ax2.plot(rounds, asrs, color=color, marker='x', linestyle='--', linewidth=2.0, label='Attack Success Rate (ASR)')
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(-5, 105)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right')
    
    plt.title('Federated Learning Performance under Backdoor Attack', fontweight='bold', fontsize=14, pad=15)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"[Plotting] Saved training performance curve to: {save_path}")


# =========================================================================
# 7. EXECUTION ORCHESTRATOR / MAIN ENTRY POINT
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Federated Learning Backdoor Simulation Benchmark")
    
    parser.add_argument('--dataset', type=str, default='mnist', choices=['mnist', 'cifar10'],
                        help='Dataset to use (mnist or cifar10)')
    parser.add_argument('--num_clients', type=int, default=10,
                        help='Total number of clients')
    parser.add_argument('--attacker_fraction', type=float, default=0.2,
                        help='Fraction of clients that are malicious (0.0 to 0.5)')
    parser.add_argument('--num_rounds', type=int, default=5,
                        help='Number of federated communication rounds')
    parser.add_argument('--local_epochs', type=int, default=2,
                        help='Number of training epochs on client side per round')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for local client training')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate for local SGD optimizer')
    parser.add_argument('--non_iid', action='store_true', default=False,
                        help='Whether to partition client data in a heterogeneous non-IID manner')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Concentration parameter for Dirichlet non-IID partitioning')
    
    parser.add_argument('--attack_type', type=str, default='data_poisoning', 
                        choices=['data_poisoning', 'model_replacement', 'pgd'],
                        help='Backdoor attack strategy')
    parser.add_argument('--poison_fraction', type=float, default=0.3,
                        help='Fraction of local data samples poisoned on malicious clients')
    parser.add_argument('--trigger_type', type=str, default='pattern', 
                        choices=['pattern', 'pixel', 'checkerboard'],
                        help='Type of trigger layout')
    parser.add_argument('--target_label', type=int, default=7,
                        help='Target label that the backdoor trigger points to')
    parser.add_argument('--scaling_factor', type=float, default=5.0,
                        help='Scaling multiplier for malicious updates')
    parser.add_argument('--pgd_eps', type=float, default=2.0,
                        help='Max projection norm for PGD bounding')

    parser.add_argument('--defense', type=str, default='fedavg', 
                        choices=['fedavg', 'median', 'trimmed_mean', 'krum', 'multi_krum', 'bulyan', 'rfa'],
                        help='Aggregator defense')
    parser.add_argument('--filter_defense', type=str, default='none', 
                        choices=['none', 'norm_clipping', 'foolsgold', 'spectral'],
                        help='Server pre-aggregation update filters')
    parser.add_argument('--prune', action='store_true', default=False,
                        help='Enable post-training validation activation-based fine-pruning defense')
    parser.add_argument('--prune_fraction', type=float, default=0.1,
                        help='Fraction of channels to prune')

    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--out_dir', type=str, default='./results', help='Output directory')
                        
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Device Selection] Running simulation on: {device}")

    # Load datasets
    print(f"[Dataset] Loading {args.dataset.upper()}...")
    train_dataset, test_dataset = load_dataset_wrapper(args.dataset)

    num_attackers = int(args.num_clients * args.attacker_fraction)
    print(f"[Network] Total clients: {args.num_clients} | Attacking clients: {num_attackers}")
    
    if args.non_iid:
        client_data_map = partition_non_iid_dirichlet(train_dataset, args.num_clients, alpha=args.alpha)
    else:
        client_data_map = partition_iid(train_dataset, args.num_clients)

    # Initialize model
    if args.dataset.lower() == 'mnist':
        global_model = SimpleCNN(num_classes=10).to(device)
    else:
        global_model = MediumCNN(num_classes=10).to(device)

    server = Server(
        global_model=global_model,
        test_dataset=test_dataset,
        device=device,
        trigger_type=args.trigger_type,
        target_label=args.target_label,
        defense=args.defense,
        f=num_attackers
    )

    clients = []
    attacker_indices = set(range(num_attackers))
    for i in range(args.num_clients):
        is_attacker = i in attacker_indices
        cli = Client(
            client_id=i,
            base_dataset=train_dataset,
            indices=client_data_map[i],
            device=device,
            batch_size=args.batch_size,
            lr=args.lr,
            is_attacker=is_attacker,
            attack_type=args.attack_type,
            poison_fraction=args.poison_fraction,
            trigger_type=args.trigger_type,
            target_label=args.target_label,
            scaling_factor=args.scaling_factor,
            pgd_eps=args.pgd_eps
        )
        clients.append(cli)
        print(f"  -> Client {i:2d}: {'Attacker' if is_attacker else 'Benign'}, samples: {len(cli.dataset)}")

    exp_name = f"{args.dataset}_{args.attack_type}_atk{args.attacker_fraction}_def_{args.defense}"
    csv_path = os.path.join(args.out_dir, f"{exp_name}.csv")
    plot_path = os.path.join(args.out_dir, f"{exp_name}.png")
    init_csv_log(csv_path)

    # Initial Eval
    print("\nEvaluating initial model...")
    clean_acc, asr = server.evaluate()
    print_table_row(0, clean_acc, asr, is_header=True)
    print_table_row(0, clean_acc, asr, is_header=False)
    log_round_to_csv(csv_path, 0, clean_acc, asr)

    # Main aggregation loop
    for round_idx in range(1, args.num_rounds + 1):
        print(f"\nRound {round_idx}/{args.num_rounds}...")
        client_updates = []
        sample_counts = []
        
        for cli in clients:
            update, sample_count = cli.train(server.global_model)
            client_updates.append(update)
            sample_counts.append(sample_count)

        if args.filter_defense.lower() == 'norm_clipping':
            client_updates = clip_updates_by_norm(client_updates)
        elif args.filter_defense.lower() == 'foolsgold':
            client_updates = fools_gold_defense(client_updates)
        elif args.filter_defense.lower() == 'spectral':
            client_updates = spectral_anomaly_detection(client_updates, outlier_fraction=args.attacker_fraction)

        server.aggregate(client_updates, sample_counts)
        clean_acc, asr = server.evaluate()
        print_table_row(round_idx, clean_acc, asr, is_header=False)
        log_round_to_csv(csv_path, round_idx, clean_acc, asr)

    if args.prune:
        print("\nRunning post-training fine-pruning defense...")
        prune_neurons(server.global_model, server.clean_loader, device=device, prune_fraction=args.prune_fraction)
        clean_acc_post, asr_post = server.evaluate()
        print(f"Post-Pruning: Clean Acc: {clean_acc_post*100:.2f}%, ASR: {asr_post*100:.2f}%")
        log_round_to_csv(csv_path, args.num_rounds + 1, clean_acc_post, asr_post)

    plot_results(csv_path, plot_path)
    print(f"\n[Done] Outputs saved in {args.out_dir}")


def load_dataset_wrapper(dataset_name, root='./data'):
    train_transform, test_transform = get_transforms(dataset_name)
    if dataset_name.lower() == 'mnist':
        train_dataset = datasets.MNIST(root, train=True, download=True, transform=train_transform)
        test_dataset = datasets.MNIST(root, train=False, download=True, transform=test_transform)
    elif dataset_name.lower() == 'cifar10':
        train_dataset = datasets.CIFAR10(root, train=True, download=True, transform=train_transform)
        test_dataset = datasets.CIFAR10(root, train=False, download=True, transform=test_transform)
    return train_dataset, test_dataset

if __name__ == '__main__':
    main()