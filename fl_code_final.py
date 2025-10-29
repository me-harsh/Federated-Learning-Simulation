import os
import copy
import random
import threading
import queue
import logging
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, ConcatDataset, Subset

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fl_training.log'),
        logging.StreamHandler()
    ]
)

# -------------------------
# 1. Define CNN Model
# -------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(64)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.relu(self.bn3(self.conv3(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)
        return x

# -------------------------
# 2. Data Preparation
# -------------------------
transform_train = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_test = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Load the full dataset
full_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

# Split into server data, validation data and client data
total_samples = len(full_dataset)
server_size = int(0.1 * total_samples)  # 10% for server
val_size = int(0.1 * total_samples)     # 10% for validation
client_size = total_samples - server_size - val_size  # Rest for clients

server_dataset, val_dataset, client_dataset = random_split(
    full_dataset, 
    [server_size, val_size, client_size],
    generator=torch.Generator().manual_seed(42)
)

# Create a separate validation loader
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

# Function to create non-IID data partitions
def create_non_iid_partitions(dataset, num_clients, alpha=0.98):
    """
    Creates non-IID partitions of the dataset using a Dirichlet distribution
    
    Args:
        dataset: The dataset to partition
        num_clients: Number of clients to create partitions for
        alpha: Dirichlet concentration parameter (smaller alpha = more non-IID)
    
    Returns:
        List of dataset subsets for each client
    """
    labels = np.array([target for _, target in dataset])
    num_classes = len(np.unique(labels))
    label_indices = {i: np.where(labels == i)[0] for i in range(num_classes)}
    
    client_partitions = [[] for _ in range(num_clients)]
    
    # Use Dirichlet distribution to determine the proportion of each class for each client
    proportions = np.random.dirichlet(np.repeat(alpha, num_clients), num_classes)
    
    # Allocate samples according to the proportions
    for class_idx in range(num_classes):
        class_indices = label_indices[class_idx]
        np.random.shuffle(class_indices)
        
        # Split indices according to proportions
        proportions_normalized = proportions[class_idx] / proportions[class_idx].sum()
        proportions_len = (np.cumsum(proportions_normalized) * len(class_indices)).astype(int)[:-1]
        class_splits = np.split(class_indices, proportions_len)
        
        # Assign splits to clients
        for client_idx, indices in enumerate(class_splits):
            client_partitions[client_idx].extend(indices.tolist())
    
    # Create Subsets from the partitioned indices
    client_datasets = [Subset(dataset, partition) for partition in client_partitions]
    
    # Log distribution statistics
    logging.info("Class distribution across clients:")
    for i, subset in enumerate(client_datasets):
        subset_labels = [labels[idx] for idx in subset.indices]
        class_counts = np.bincount(subset_labels, minlength=num_classes)
        logging.info(f"Client {i}: samples={len(subset)}, class_counts={class_counts}")
    
    return client_datasets

# Create non-IID client datasets
num_clients = 100
client_datasets = create_non_iid_partitions(client_dataset, num_clients, alpha=0.98)

# -------------------------
# 3. Simulate Client Attributes
# -------------------------
clients = []
for cid in range(num_clients):
    attr = {
        'battery': random.uniform(30, 100),
        'comm_strength': random.uniform(0.3, 1),
        'compute_power': random.uniform(0.3, 1),
        'comm_type': random.choice(['free', 'paid']),
        'data_size': len(client_datasets[cid]),
        'used_indices': set(client_datasets[cid].indices)  # Track initial indices
    }
    clients.append((cid, attr, client_datasets[cid]))

# -------------------------A
# 4. Model Aggregation with Weighted Averaging
# -------------------------
def weighted_average_state_dicts(state_dicts, weights):
    """
    Perform weighted averaging of model parameters
    
    Args:
        state_dicts: List of model state dictionaries
        weights: List of weights for each state dict
    
    Returns:
        Weighted average state dict
    """
    # Normalize weights
    weights = np.array(weights) / sum(weights)
    
    avg = copy.deepcopy(state_dicts[0])
    
    for key in avg:
    # Initialize with zeros of the same type
        avg[key] = torch.zeros_like(avg[key])
        
    for i, sd in enumerate(state_dicts):
        for key in sd:
            # Convert to float for calculation, then back to original type
            weighted_update = (sd[key].float() * float(weights[i])).to(avg[key].dtype)
            avg[key] += weighted_update
    return avg


# -------------------------
# 5. Federated Learning Simulation
# -------------------------

def get_new_data_for_client(cid, round_num, full_dataset, client_data, used_indices):
    """Get new data for client, ensuring no duplicates and tracking used indices"""
    # Generate fixed random indices based on client ID and round number for reproducibility
    random.seed(cid * 1000 + round_num)
    
    new_data_size = 50  # Number of new samples per round
    
    # Get indices that are available (not in server or validation data)
    available_indices = set(range(len(full_dataset))) - set(server_dataset.indices) - set(val_dataset.indices)
    
    # Exclude indices that the client has already used
    available_indices = available_indices - used_indices
    
    available_indices = list(available_indices)
    
    if len(available_indices) >= new_data_size:
        indices = random.sample(available_indices, new_data_size)
        # Add new indices to used_indices
        used_indices.update(indices)
        new_data = Subset(full_dataset, indices)
        return new_data, used_indices
    else:
        logging.warning(f"Not enough new data available for client {cid} in round {round_num}")
        return Subset(full_dataset, available_indices[:min(new_data_size, len(available_indices))]), used_indices

def evaluate_model(model, data_loader, device='cpu'):
    """Evaluate model accuracy on the provided data loader"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    accuracy = correct / total
    return accuracy

def client_update(cid, data, global_state, result_q, local_epochs, batch_size, lr, rnd, device='cpu'):
    """
    Performs local training for a client and saves the model update
    """
    # Set device-specific random seed for reproducibility
    torch.manual_seed(cid * 1000 + rnd)
    
    model = SimpleCNN(num_classes=10).to(device)
    model.load_state_dict(global_state)
    
    # Use SGD with momentum and weight decay
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    
    # Modified: Slower per-epoch decay - only decay after full local pass
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=local_epochs, gamma=0.95)
    
    criterion = nn.CrossEntropyLoss()
    
    # Get new data for this round (if available)
    try:
        # Get client's used_indices from the clients list
        client_info = next((c for c in clients if c[0] == cid), None)
        if client_info is None:
            raise ValueError(f"Client {cid} not found")
            
        used_indices = client_info[1]['used_indices']
        new_data, updated_used_indices = get_new_data_for_client(cid, rnd, full_dataset, data, used_indices)
        
        # Update the client's used_indices
        client_info[1]['used_indices'] = updated_used_indices
        
        # Combine with existing data
        combined_data = ConcatDataset([data, new_data])
        
        # Log the data size growth
        logging.info(f"Client {cid} data size: {len(data)} → {len(combined_data)} samples")
    except Exception as e:
        logging.error(f"Error adding new data for client {cid}: {e}")
        combined_data = data
    
    # Create data loader
    loader = DataLoader(combined_data, batch_size=batch_size, shuffle=True)
    
    client_samples = len(combined_data)
    logging.info(f"Client {cid} starting round {rnd} with {client_samples} samples")

    # Track metrics
    best_loss = float('inf')
    epoch_metrics = []  # Track metrics for each epoch
    
    for ep in range(local_epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (imgs, labels) in enumerate(loader):
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        # Update learning rate only after full local pass
        if ep == local_epochs - 1:
            scheduler.step()
        
        avg_loss = epoch_loss / len(loader)
        accuracy = correct / total
        
        # Store metrics for this epoch
        epoch_metrics.append({
            'epoch': ep,
            'loss': avg_loss,
            'accuracy': accuracy,
            'learning_rate': scheduler.get_last_lr()[0]
        })
        
        logging.info(f"Client {cid} | Round {rnd} | Epoch {ep} | Loss: {avg_loss:.4f} | Acc: {accuracy:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best local model
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = f"client_models/client_{cid}_round_{rnd}_best.pt"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
    
    # Log learning progress summary
    logging.info(f"\nClient {cid} Round {rnd} Learning Progress Summary:")
    logging.info(f"Initial Loss: {epoch_metrics[0]['loss']:.4f} | Final Loss: {epoch_metrics[-1]['loss']:.4f}")
    logging.info(f"Initial Acc: {epoch_metrics[0]['accuracy']:.4f} | Final Acc: {epoch_metrics[-1]['accuracy']:.4f}")
    logging.info(f"Learning Rate Range: {epoch_metrics[0]['learning_rate']:.6f} to {epoch_metrics[-1]['learning_rate']:.6f}")
    
    # Return updated state_dict, number of samples, and the combined dataset
    result_q.put((model.state_dict(), client_samples, combined_data))

def pretrain_global_model(server_dataset, num_epochs=3, batch_size=64, lr=0.01, device='cpu'):
    """Pretrain the global model on server data"""
    logging.info("Pretraining global model on server data...")
    
    model = SimpleCNN(num_classes=10).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    loader = DataLoader(server_dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        accuracy = correct / total
        logging.info(f"Pretrain Epoch {epoch} | Loss: {epoch_loss/len(loader):.4f} | Acc: {accuracy:.4f}")
    
    # Evaluate on validation set
    val_acc = evaluate_model(model, val_loader, device)
    logging.info(f"Pretrained model validation accuracy: {val_acc:.4f}")
    
    return model.state_dict()

def select_clients(clients, round_num):
    """Select all clients that meet the eligibility criteria"""
    # As rounds progress, relax client selection criteria slightly
    battery_threshold = max(20, 40 - round_num * 2)  # Decrease battery requirement over time
    comm_threshold = max(0.15, 0.3 - round_num * 0.01)  # Decrease communication strength requirement
    
    # Filter clients that meet the criteria
    eligible = [
        c for c in clients 
        if c[1]['battery'] > battery_threshold 
        and c[1]['comm_strength'] > comm_threshold
        and (c[1]['comm_type'] == 'paid' or c[1]['battery'] > battery_threshold + 10)
    ]
    
    # Log selection metrics
    logging.info(f"Round {round_num} | Selected {len(eligible)}/{len(clients)} clients")
    logging.info(f"Selection criteria: battery > {battery_threshold}, comm_strength > {comm_threshold}")
    
    return eligible

def federated_training(global_rounds=10, local_epochs=3, batch_size=64, 
                       lr=0.01, lr_decay=0.99, target_accuracy=0.85, device='cpu'):
    """
    Run federated training with improved aggregation and client selection
    Sequential client processing version to control CPU usage
    """
    # Create result directories
    os.makedirs("client_models", exist_ok=True)
    os.makedirs("global_models", exist_ok=True)
    
    # Pretrain global model on server data
    global_state = pretrain_global_model(server_dataset, num_epochs=3, batch_size=batch_size, lr=lr, device=device)
    
    # Initialize global model with pretrained weights
    global_model = SimpleCNN(num_classes=10).to(device)
    global_model.load_state_dict(global_state)
    
    # Track metrics for each round
    round_accuracies = []
    best_accuracy = 0.0
    clients_selected_per_round = []  # Track number of clients selected each round
    
    # Initialize momentum for FedAvg
    momentum_dict = copy.deepcopy(global_state)
    for key in momentum_dict:
        momentum_dict[key] = torch.zeros_like(momentum_dict[key])
    momentum_beta = 0.9  # Momentum coefficient
    
    for rnd in range(global_rounds):
        logging.info(f"\n--- Starting Global Round {rnd} ---")
        
        # Adjust learning rate with decay
        current_lr = lr * (lr_decay ** rnd)
        logging.info(f"Current learning rate: {current_lr:.6f}")
        
        # Select all eligible clients
        selected = select_clients(clients, rnd)
        clients_selected_per_round.append(len(selected))
        
        # Process clients sequentially but collect all updates before aggregation
        states = []
        weights = []
        
        logging.info(f"Processing {len(selected)} clients sequentially for round {rnd}")
        
        # Process each client one by one (serially)
        for client_idx, (cid, attr, data) in enumerate(selected):
            logging.info(f"Round {rnd} | Processing client {cid} ({client_idx+1}/{len(selected)})")
            
            # Create a temporary queue just for this client
            result_q = queue.Queue()
            
            # Call client_update directly (not in a thread)
            client_update(cid, data, global_state, result_q, local_epochs, batch_size, current_lr, rnd, device)
            
            # Get the result and store it (don't aggregate yet)
            state, sample_size, combined_data = result_q.get()
            states.append(state)
            weights.append(sample_size)  # Weight by number of samples
            
            # Update the client's dataset with the accumulated data
            clients[cid] = (cid, attr, combined_data)
            
            logging.info(f"Finished client {cid} training")
        
        # After all clients have completed training, perform aggregation
        logging.info(f"All {len(selected)} clients completed training for round {rnd}. Performing aggregation...")
        
        if not states:
            logging.error(f"No client updates received in round {rnd}!")
            continue
            
        # Weighted average of client updates
        new_global_state = weighted_average_state_dicts(states, weights)
        
        # Apply momentum to global update
        for key in global_state:
            momentum_dict[key] = momentum_beta * momentum_dict[key] + (1 - momentum_beta) * (new_global_state[key] - global_state[key])
            global_state[key] = global_state[key] + momentum_dict[key]
        
        global_model.load_state_dict(global_state)

        # Evaluate on validation set
        val_acc = evaluate_model(global_model, val_loader, device)
        round_accuracies.append(val_acc)
        
        logging.info(f"Global Model Validation Accuracy after round {rnd}: {val_acc * 100:.2f}%")
        logging.info(f"Number of clients in round {rnd}: {len(selected)}")
        
        # Save global model checkpoint
        torch.save(global_state, f"global_models/global_model_round_{rnd}.pt")
        
        # Save best model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(global_state, "global_models/global_model_best.pt")
            logging.info(f"New best model saved with accuracy: {best_accuracy * 100:.2f}%")

        # Check if target accuracy is reached
        if val_acc >= target_accuracy:
            logging.info(f"Target accuracy of {target_accuracy*100}% reached!")
            break

    # Save final global model
    torch.save(global_state, "global_models/global_model_final.pt")
    logging.info("Federated training complete.\nFinal global model saved.")
    
    # Log client participation statistics
    logging.info("\nClient Participation Statistics:")
    logging.info(f"Average clients per round: {np.mean(clients_selected_per_round):.2f}")
    logging.info(f"Min clients in a round: {min(clients_selected_per_round)}")
    logging.info(f"Max clients in a round: {max(clients_selected_per_round)}")
    
    # Final evaluation on test set
    test_loader = DataLoader(testset, batch_size=128, shuffle=False)
    test_acc = evaluate_model(global_model, test_loader, device)
    logging.info(f"Final Global Model Test Accuracy: {test_acc * 100:.2f}%")
    
    return global_model, round_accuracies, test_acc, clients_selected_per_round

# -------------------------
# 6. Training on Centralized Data (for comparison)
# -------------------------
def centralized_training(num_epochs=10, batch_size=128, lr=0.01, device='cpu'):
    """Train a centralized model with proper data separation for fair comparison"""
    logging.info("\n--- Starting Centralized Training ---")
    
    # Combine server data and client data for training (no validation data)
    combined_train_data = ConcatDataset([server_dataset, client_dataset])
    train_loader = DataLoader(combined_train_data, batch_size=batch_size, shuffle=True)
    
    # Use the same validation set as federated learning
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Test set for final evaluation
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False)
    
    model = SimpleCNN(num_classes=10).to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0.0
    val_accuracies = []  # Track validation accuracy
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        scheduler.step()
        
        # Validation phase (same validation set as federated learning)
        val_acc = evaluate_model(model, val_loader, device)
        val_accuracies.append(val_acc)
        
        logging.info(f"Centralized | Epoch {epoch} | Train Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")
        
        # Save best model based on validation accuracy
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "centralized_model_best.pt")
    
    # Final evaluation on test set (same as federated learning)
    test_acc = evaluate_model(model, test_loader, device)
    logging.info(f"Centralized training complete with test accuracy: {test_acc:.4f}")
    
    # Save final model
    torch.save(model.state_dict(), "centralized_model_final.pt")
    
    return model, val_accuracies, test_acc

# -------------------------
# 7. Communication Cost Analysis
# -------------------------
def calculate_communication_cost(fl_model, clients_selected_per_round, num_rounds, client_datasets):
    """
    Calculate actual communication costs for FL vs Centralized
    Args:
        fl_model: The federated learning model
        clients_selected_per_round: List of number of clients selected each round
        num_rounds: Total number of rounds
        client_datasets: List of client datasets
    """
    # Calculate actual model size
    model_size_bytes = sum(p.numel() * p.element_size() for p in fl_model.parameters())
    model_size_kb = model_size_bytes / 1024
    
    # Calculate average data size per client
    avg_data_size_bytes = sum(len(dataset) * 32 * 32 * 3 * 4 for dataset in client_datasets) / len(client_datasets)
    avg_data_size_kb = avg_data_size_bytes / 1024
    
    # Federated Learning Communication
    fl_download = sum(clients_selected_per_round) * model_size_kb  # Server → Clients
    fl_upload = sum(clients_selected_per_round) * model_size_kb    # Clients → Server
    fl_total = fl_download + fl_upload
    
    # Centralized Learning Communication
    centralized_upload = sum(len(dataset) * 32 * 32 * 3 * 4 / 1024 for dataset in client_datasets)  # All data to server
    centralized_download = 0  # Only results go back
    centralized_total = centralized_upload + centralized_download
    
    # Calculate cost per round
    avg_clients_per_round = sum(clients_selected_per_round) / num_rounds
    fl_cost_per_round = (fl_download + fl_upload) / num_rounds
    
    return {
        "model_size_kb": model_size_kb,
        "avg_data_size_kb": avg_data_size_kb,
        "federated": {
            "download": fl_download,
            "upload": fl_upload,
            "total": fl_total,
            "cost_per_round": fl_cost_per_round,
            "avg_clients_per_round": avg_clients_per_round
        },
        "centralized": {
            "upload": centralized_upload,
            "download": centralized_download,
            "total": centralized_total
        }
    }

# -------------------------
# 8. Run Simulation
# -------------------------
if __name__ == "__main__":
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")
    
    # Run federated learning
    logging.info("Starting Federated Learning...")
    fl_model, fl_accuracies, fl_test_acc, clients_selected_per_round = federated_training(
        global_rounds=15,
        local_epochs=5,
        batch_size=64,
        lr=0.01,
        lr_decay=0.99,
        target_accuracy=0.85,
        device=device
    )
    
    # Run centralized learning
    logging.info("Starting Centralized Learning...")
    central_model, central_val_accuracies, central_test_acc = centralized_training(
        num_epochs=15,
        batch_size=128,
        lr=0.01,
        device=device
    )
    
    # Calculate communication costs with actual sizes
    comm_costs = calculate_communication_cost(
        fl_model=fl_model,
        clients_selected_per_round=clients_selected_per_round,
        num_rounds=15,
        client_datasets=[data for _, _, data in clients]
    )
    
    # Log comparison results
    logging.info("\n--- Federated vs Centralized Learning Results ---")
    logging.info(f"Federated validation accuracy: {fl_accuracies[-1]:.4f}")
    logging.info(f"Centralized validation accuracy: {central_val_accuracies[-1]:.4f}")
    logging.info(f"Federated test accuracy: {fl_test_acc:.4f}")
    logging.info(f"Centralized test accuracy: {central_test_acc:.4f}")
    
    logging.info("\n--- Communication Cost Analysis ---")
    logging.info(f"Model size: {comm_costs['model_size_kb']:.2f} KB")
    logging.info(f"Average client data size: {comm_costs['avg_data_size_kb']:.2f} KB")
    
    logging.info("\nFederated Learning Communication:")
    logging.info(f"Total download: {comm_costs['federated']['download']:.2f} KB")
    logging.info(f"Total upload: {comm_costs['federated']['upload']:.2f} KB")
    logging.info(f"Total cost: {comm_costs['federated']['total']:.2f} KB")
    logging.info(f"Average cost per round: {comm_costs['federated']['cost_per_round']:.2f} KB")
    logging.info(f"Average clients per round: {comm_costs['federated']['avg_clients_per_round']:.2f}")
    
    logging.info("\nCentralized Learning Communication:")
    logging.info(f"Total upload: {comm_costs['centralized']['upload']:.2f} KB")
    logging.info(f"Total download: {comm_costs['centralized']['download']:.2f} KB")
    logging.info(f"Total cost: {comm_costs['centralized']['total']:.2f} KB")
    
    logging.info(f"\nRatio (FL/Centralized): {comm_costs['federated']['total']/comm_costs['centralized']['total']:.2f}x")
    
    logging.info("\nSimulation complete!")