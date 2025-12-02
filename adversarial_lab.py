import torch
import torch.nn as nn

class Attacker:
    def __init__(self, network, power=0.15, step_size=0.02, steps=10):
        self.network = network
        self.power = power
        self.step_size = step_size
        self.steps = steps
        self.loss_func = nn.CrossEntropyLoss()

    def basic_attack(self, data, target):
        data_copy = data.clone().detach().requires_grad_(True)
        
        output = self.network(data_copy)
        loss = self.loss_func(output, target)
        self.network.zero_grad()
        loss.backward()
        
        grad = data_copy.grad.data
        perturbed = data + self.power * grad.sign()
        
        return torch.clamp(perturbed, 0, 1)

    def advanced_attack(self, data, target):
        original = data.clone().detach()
        perturbed = data.clone().detach() + torch.empty_like(data).uniform_(-self.power, self.power)
        perturbed = torch.clamp(perturbed, 0, 1).requires_grad_(True)

        for _ in range(self.steps):
            output = self.network(perturbed)
            loss = self.loss_func(output, target)
            
            self.network.zero_grad()
            loss.backward()

            with torch.no_grad():
                grad = perturbed.grad.sign()
                perturbed += self.step_size * grad
                
                diff = torch.clamp(perturbed - original, -self.power, self.power)
                perturbed = original + diff
                perturbed = torch.clamp(perturbed, 0, 1)
                
            perturbed.requires_grad_(True)

        return perturbed.detach()