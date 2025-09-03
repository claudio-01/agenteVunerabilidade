
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Dataset dummy: snippets de código e rótulos (1 para vulnerável, 0 para seguro)
# Esses são exemplos educacionais; expanda com mais snippets reais.
data = [
    ("SELECT * FROM users WHERE id = ' + user_input + '", 1),  # Vulnerável: injeção SQL
    ("SELECT * FROM users WHERE id = ?", 0),  # Seguro: prepared statement
    ("exec('code from ' + input_var)", 1),  # Vulnerável: injeção de código
    ("exec(secure_code)", 0),  # Seguro
] * 10  # Duplicar para mais dados de treino

# Construir vocabulário a partir dos snippets
vocab = set()
for text, _ in data:
    vocab.update(text.split())
vocab = list(vocab)
word_to_ix = {word: i for i, word in enumerate(vocab)}
vocab_size = len(vocab)

# Função para criar vetor Bag of Words (BoW)
def make_bow(text):
    vec = torch.zeros(vocab_size)
    for word in text.split():
        if word in word_to_ix:
            vec[word_to_ix[word]] += 1
    return vec

# Preparar dados para treino
X = torch.stack([make_bow(text) for text, _ in data])
y = torch.tensor([label for _, label in data], dtype=torch.float32).unsqueeze(1)

# Modelo simples: regressão logística com sigmoide
class SimpleClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.linear = nn.Linear(input_size, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.linear(x))

model = SimpleClassifier(vocab_size)
criterion = nn.BCELoss()  # Loss para classificação binária
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Treinamento
for epoch in range(100):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# Teste com novos snippets
test_text = "SELECT * FROM users WHERE id = ' + input_var + '"
test_vec = make_bow(test_text)
pred = model(test_vec.unsqueeze(0))
print(f"Predição para vulnerável: {pred.item()}")  # Esperado: próximo de 1

test_text_safe = "SELECT * FROM users WHERE id = ?"
test_vec_safe = make_bow(test_text_safe)
pred_safe = model(test_vec_safe.unsqueeze(0))
print(f"Predição para seguro: {pred_safe.item()}")  # Esperado: próximo de 0