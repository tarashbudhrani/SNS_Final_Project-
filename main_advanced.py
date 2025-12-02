import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from traffic_generator import NetworkTraffic
from neural_architectures import IDSModel
from adversarial_lab import Attacker

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(network, loader, opt, loss_func):
    network.train()
    for data, labels in loader:
        data, labels = data.to(DEVICE), labels.to(DEVICE)
        opt.zero_grad()
        out = network(data)
        loss = loss_func(out, labels)
        loss.backward()
        opt.step()

def train_defensive(network, loader, opt, loss_func, attacker):
    network.train()
    for data, labels in loader:
        data, labels = data.to(DEVICE), labels.to(DEVICE)
        
        bad_data = attacker.advanced_attack(data, labels)
        
        opt.zero_grad()
        out = network(bad_data)
        loss = loss_func(out, labels)
        loss.backward()
        opt.step()

def test(network, loader, attacker=None, mode="clean"):
    network.eval()
    all_preds = []
    all_true = []
    
    for data, labels in loader:
        data, labels = data.to(DEVICE), labels.to(DEVICE)
        
        if mode == "basic":
            data = attacker.basic_attack(data, labels)
        elif mode == "advanced":
            data = attacker.advanced_attack(data, labels)
            
        with torch.no_grad():
            out = network(data)
            preds = out.argmax(dim=1)
            
        all_preds.extend(preds.cpu().numpy())
        all_true.extend(labels.cpu().numpy())
        
    acc = accuracy_score(all_true, all_preds)
    print(f"Accuracy [{mode}]: {acc:.4f}")

def main():
    print("Starting IDS Experiment...")
    
    traffic = NetworkTraffic(count=5000)
    train_loader, test_loader = traffic.get_data()

    ids = IDSModel(input_size=40).to(DEVICE)
    opt = optim.Adam(ids.parameters(), lr=0.001)
    loss_func = nn.CrossEntropyLoss()

    print("\nPhase 1: Standard Training")
    for i in range(5):
        train(ids, train_loader, opt, loss_func)
    
    test(ids, test_loader, mode="clean")

    attacker = Attacker(ids)
    print("\nPhase 2: Attacking the System")
    test(ids, test_loader, attacker, mode="basic")
    test(ids, test_loader, attacker, mode="advanced")

    print("\nPhase 3: Defensive Training")
    opt = optim.Adam(ids.parameters(), lr=0.0005)
    for i in range(5):
        train_defensive(ids, train_loader, opt, loss_func, attacker)

    print("\nPhase 4: Final Robustness Check")
    test(ids, test_loader, attacker, mode="advanced")

if __name__ == "__main__":
    main()