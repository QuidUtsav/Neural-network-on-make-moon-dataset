import torch
import torch.nn as nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X_np, y_np = make_moons(n_samples=1000, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X_np, y_np, test_size = 0.2, random_state=42)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

print(X_train.shape)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1=nn.Linear(2,16)
        self.layer2= nn.Linear(16,1)
    
    def forward(self,x):
        x=torch.relu(self.layer1(x))
        x = self.layer2(x)
        return x


model = MLP()

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.1)

for epoch in range(3000):
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output,y_train)
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f'Epoch{epoch} with Loss:{loss}')
        
with torch.no_grad():
    out = model(X_test)
    probs = torch.sigmoid(out)
    predictions = (probs>0.5).float()

accuracy = accuracy_score(y_test.numpy(),predictions.numpy())
print(accuracy)