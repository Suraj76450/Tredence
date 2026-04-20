# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torchvision
# import torchvision.transforms as transforms

# class PrunableLinear(nn.Module):
#     def __init__(self, in_features, out_features):
#         super().__init__()
        
#         self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
#         self.bias = nn.Parameter(torch.zeros(out_features))
        
#         self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

#     def forward(self, x):
#         gates = torch.sigmoid(self.gate_scores)
#         pruned_weights = self.weight * gates
#         return F.linear(x, pruned_weights, self.bias)
    

# class Net(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.fc1 = PrunableLinear(32*32*3, 512)
#         self.fc2 = PrunableLinear(512, 256)
#         self.fc3 = PrunableLinear(256, 10)

#     def forward(self, x):
#         x = x.view(x.size(0), -1)
#         x = F.relu(self.fc1(x))
#         x = F.relu(self.fc2(x))
#         x = self.fc3(x)
#         return x    
    
# transform = transforms.Compose([
#     transforms.ToTensor()
# ])

# trainset = torchvision.datasets.CIFAR10(
#     root='./data', train=True, download=True, transform=transform
# )

# trainloader = torch.utils.data.DataLoader(
#     trainset, batch_size=64, shuffle=True
# )

# testset = torchvision.datasets.CIFAR10(
#     root='./data', train=False, download=True, transform=transform
# )

# testloader = torch.utils.data.DataLoader(
#     testset, batch_size=64, shuffle=False
# )

# print("Dataset loaded successfully")    

# def sparsity_loss(model):
#     total = 0
#     for module in model.modules():
#         if isinstance(module, PrunableLinear):
#             gates = torch.sigmoid(module.gate_scores)
#             total += gates.sum()
#     return total

# model = Net()

# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# criterion = nn.CrossEntropyLoss()

# lambda_ = 1e-3   # controls pruning strength

# print("Starting training...")

# for epoch in range(10):   # keep small for now
#     running_loss = 0
    
#     for images, labels in trainloader:
        
#         outputs = model(images)
        
#         loss_cls = criterion(outputs, labels)
#         loss_sparse = sparsity_loss(model)
        
#         loss = loss_cls + lambda_ * loss_sparse
        
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
        
#         running_loss += loss.item()

#     print(f"Epoch {epoch+1}, Loss: {running_loss:.2f}")

# print("\nEvaluating model...")

# correct = 0
# total = 0

# with torch.no_grad():
#     for images, labels in testloader:
#         outputs = model(images)
#         _, predicted = torch.max(outputs, 1)
        
#         total += labels.size(0)
#         correct += (predicted == labels).sum().item()

# accuracy = 100 * correct / total
# print(f"Test Accuracy: {accuracy:.2f}%")    


# def calculate_sparsity(model, threshold=1e-2):
#     total = 0
#     zero = 0
    
#     for module in model.modules():
#         if isinstance(module, PrunableLinear):
#             gates = torch.sigmoid(module.gate_scores)
            
#             total += gates.numel()
#             zero += (gates < threshold).sum().item()
    
#     return 100 * zero / total

# sparsity = calculate_sparsity(model)
# print(f"Sparsity: {sparsity:.2f}%")
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import os
import csv

# -------------------------------
# Model Definition
# -------------------------------

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(32*32*3, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# -------------------------------
# Dataset
# -------------------------------

transform = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform
)

testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

print("Dataset loaded successfully")


# -------------------------------
# Loss Functions
# -------------------------------

def sparsity_loss(model):
    total = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            total += gates.sum()
    return total


def calculate_sparsity(model, threshold=1e-2):
    total = 0
    zero = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            total += gates.numel()
            zero += (gates < threshold).sum().item()

    return 100 * zero / total


# -------------------------------
# Create Results Folder + CSV
# -------------------------------

results_folder = "results"
os.makedirs(results_folder, exist_ok=True)

results_file = os.path.join(results_folder, "results.csv")

# Write header once
if not os.path.exists(results_file):
    with open(results_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Lambda", "Accuracy (%)", "Sparsity (%)"])


# -------------------------------
# Training + Evaluation Loop
# -------------------------------

lambda_values = [1e-5, 1e-4, 1e-3, 1e-2]

for lambda_ in lambda_values:

    print(f"\nRunning for lambda = {lambda_}")

    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("Starting training...")

    # Training
    for epoch in range(10):
        running_loss = 0

        for images, labels in trainloader:
            outputs = model(images)

            loss_cls = criterion(outputs, labels)
            loss_sparse = sparsity_loss(model)

            loss = loss_cls + lambda_ * loss_sparse

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {running_loss:.2f}")

    # Evaluation
    print("Evaluating model...")

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    sparsity = calculate_sparsity(model)

    print(f"Lambda: {lambda_} | Accuracy: {accuracy:.2f}% | Sparsity: {sparsity:.2f}%")

    # Save to CSV
    with open(results_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([f"{lambda_:.0e}", f"{accuracy:.2f}", f"{sparsity:.2f}"])

print(f"\nAll results saved in: {results_file}")