import torch
from model.TPN import CA_NET

device = torch.device("cpu")

model = CA_NET().to(device)
model.eval()

text_embedding = torch.ones(4, 2, 150, device=device)


def generate_condition(seed):
    torch.manual_seed(seed)

    with torch.no_grad():
        condition, mu, logvar = model(text_embedding)

    return condition


condition_a = generate_condition(42)
condition_b = generate_condition(42)
condition_c = generate_condition(7)

print("Device:", condition_a.device)
print("Condition vector shape:", condition_a.shape)

same_result = torch.allclose(condition_a, condition_b)
print("Same seed produces identical output:", same_result)

difference = torch.mean(
    torch.abs(condition_a - condition_c)
).item()

print("Mean difference with another seed:", difference)

print("\n--- Attention CPU Test ---")

from model.TPN import Attn

attention = Attn(
    hidden_size=150,
    max_length=4
).to(device)

attention.eval()

hidden = torch.randn(2, 150, device=device)
encoder_outputs = torch.randn(4, 2, 150, device=device)

with torch.no_grad():
    attention_weights = attention(
        hidden,
        encoder_outputs,
        [4, 4]
    )

print("Attention device:", attention_weights.device)
print("Attention shape:", attention_weights.shape)
print(
    "Attention sum:",
    attention_weights.sum(dim=2)
)