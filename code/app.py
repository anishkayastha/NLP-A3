#!/usr/bin/env python3
"""
English → Nepali MT Web App
Run: cd code/ && python app.py → http://localhost:7860

Architecture matches main.ipynb exactly:
  - Encoder: ScaledDotProductAttention (self-attention)
  - Decoder: ScaledDotProductAttention (self-attention)
            + GeneralMultiHeadAttention OR AdditiveMultiHeadAttention (cross-attention)
"""
import torch
import torch.nn as nn
import re
import gradio as gr
import spacy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
UNK_IDX, PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3

# ==================== TOKENIZERS ====================
nlp_en = spacy.load("en_core_web_sm")

def tokenize_en(text):
    return [tok.text.lower() for tok in nlp_en.tokenizer(text.strip())]

# ==================== LOAD CONFIG ====================
print("Loading config...")
config = torch.load('config.pt', map_location=device, weights_only=False)
src_stoi = config['src_stoi']
trg_itos = config['trg_itos']
best_name = config['best_name']
best_attn_type = "general" if "General" in best_name else "additive"
p = config['model_params']

print(f"  Vocab: EN={p['input_dim']}, NE={p['output_dim']}")
print(f"  Model: HID={p['hid_dim']}, L={p['n_layers']}, H={p['n_heads']}, PF={p['pf_dim']}")
print(f"  Best: {best_name} ({best_attn_type})")


# ==================== MODEL ARCHITECTURE ====================
# Must match main.ipynb EXACTLY (same class names, same attribute names)

class PositionwiseFeedforwardLayer(nn.Module):
    def __init__(self, hid_dim, pf_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(hid_dim, pf_dim)
        self.fc2 = nn.Linear(pf_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.fc2(self.dropout(torch.relu(self.fc1(x))))


class ScaledDotProductAttention(nn.Module):
    """Standard Transformer self-attention: softmax(QK^T / sqrt(d_k)) * V"""
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)
        self.fc_o = nn.Linear(hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim])).to(device)
    def forward(self, query, key, value, mask=None):
        bs = query.shape[0]
        Q = self.fc_q(query).view(bs, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.fc_k(key).view(bs, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.fc_v(value).view(bs, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        attention = torch.softmax(energy, dim=-1)
        x = torch.matmul(self.dropout(attention), V)
        x = x.permute(0, 2, 1, 3).contiguous().view(bs, -1, self.hid_dim)
        return self.fc_o(x), attention


class GeneralMultiHeadAttention(nn.Module):
    """Multi-Head Attention with General (unscaled dot-product) scoring."""
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()
        assert hid_dim % n_heads == 0
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)
        self.fc_o = nn.Linear(hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.shape[0]
        Q = self.fc_q(query).view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.fc_k(key).view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.fc_v(value).view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2))
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        attention = torch.softmax(energy, dim=-1)
        x = torch.matmul(self.dropout(attention), V)
        x = x.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.hid_dim)
        return self.fc_o(x), attention


class AdditiveMultiHeadAttention(nn.Module):
    """Multi-Head Attention with Additive (Bahdanau) scoring."""
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()
        assert hid_dim % n_heads == 0
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        self.head_dim = hid_dim // n_heads
        self.fc_q = nn.Linear(hid_dim, hid_dim)
        self.fc_k = nn.Linear(hid_dim, hid_dim)
        self.fc_v = nn.Linear(hid_dim, hid_dim)
        self.W1 = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.W2 = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.v = nn.Linear(self.head_dim, 1, bias=False)
        self.fc_o = nn.Linear(hid_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.shape[0]
        Q = self.fc_q(query).view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.fc_k(key).view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.fc_v(value).view(batch_size, -1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        W1_K = self.W1(K).unsqueeze(2)
        W2_Q = self.W2(Q).unsqueeze(3)
        energy = self.v(torch.tanh(W1_K + W2_Q)).squeeze(-1)
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        attention = torch.softmax(energy, dim=-1)
        x = torch.matmul(self.dropout(attention), V)
        x = x.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.hid_dim)
        return self.fc_o(x), attention


class EncoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, dropout, device):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.ff_layer_norm = nn.LayerNorm(hid_dim)
        self.self_attention = ScaledDotProductAttention(hid_dim, n_heads, dropout, device)
        self.feedforward = PositionwiseFeedforwardLayer(hid_dim, pf_dim, dropout)
        self.dropout = nn.Dropout(dropout)
    def forward(self, src, src_mask):
        _src, _ = self.self_attention(src, src, src, src_mask)
        src = self.self_attn_layer_norm(src + self.dropout(_src))
        _src = self.feedforward(src)
        src = self.ff_layer_norm(src + self.dropout(_src))
        return src


class Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim, n_layers, n_heads, pf_dim, dropout, device, max_length=100):
        super().__init__()
        self.device = device
        self.tok_embedding = nn.Embedding(input_dim, hid_dim)
        self.pos_embedding = nn.Embedding(max_length, hid_dim)
        self.layers = nn.ModuleList([
            EncoderLayer(hid_dim, n_heads, pf_dim, dropout, device)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)
    def forward(self, src, src_mask):
        bs, sl = src.shape
        pos = torch.arange(0, sl).unsqueeze(0).repeat(bs, 1).to(self.device)
        src = self.dropout((self.tok_embedding(src) * self.scale) + self.pos_embedding(pos))
        for layer in self.layers:
            src = layer(src, src_mask)
        return src


class DecoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, dropout, device, cross_attn_class):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.enc_attn_layer_norm = nn.LayerNorm(hid_dim)
        self.ff_layer_norm = nn.LayerNorm(hid_dim)
        self.self_attention = ScaledDotProductAttention(hid_dim, n_heads, dropout, device)
        self.encoder_attention = cross_attn_class(hid_dim, n_heads, dropout, device)
        self.feedforward = PositionwiseFeedforwardLayer(hid_dim, pf_dim, dropout)
        self.dropout = nn.Dropout(dropout)
    def forward(self, trg, enc_src, trg_mask, src_mask):
        _trg, _ = self.self_attention(trg, trg, trg, trg_mask)
        trg = self.self_attn_layer_norm(trg + self.dropout(_trg))
        _trg, attention = self.encoder_attention(trg, enc_src, enc_src, src_mask)
        trg = self.enc_attn_layer_norm(trg + self.dropout(_trg))
        _trg = self.feedforward(trg)
        trg = self.ff_layer_norm(trg + self.dropout(_trg))
        return trg, attention


class Decoder(nn.Module):
    def __init__(self, output_dim, hid_dim, n_layers, n_heads, pf_dim, dropout, device, cross_attn_class, max_length=100):
        super().__init__()
        self.device = device
        self.tok_embedding = nn.Embedding(output_dim, hid_dim)
        self.pos_embedding = nn.Embedding(max_length, hid_dim)
        self.layers = nn.ModuleList([
            DecoderLayer(hid_dim, n_heads, pf_dim, dropout, device, cross_attn_class)
            for _ in range(n_layers)
        ])
        self.fc_out = nn.Linear(hid_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim])).to(device)
    def forward(self, trg, enc_src, trg_mask, src_mask):
        bs, tl = trg.shape
        pos = torch.arange(0, tl).unsqueeze(0).repeat(bs, 1).to(self.device)
        trg = self.dropout((self.tok_embedding(trg) * self.scale) + self.pos_embedding(pos))
        for layer in self.layers:
            trg, attention = layer(trg, enc_src, trg_mask, src_mask)
        return self.fc_out(trg), attention


class Seq2SeqTransformer(nn.Module):
    def __init__(self, encoder, decoder, src_pad_idx, trg_pad_idx, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device
    def make_src_mask(self, src):
        return (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
    def make_trg_mask(self, trg):
        trg_pad_mask = (trg != self.trg_pad_idx).unsqueeze(1).unsqueeze(2)
        tl = trg.shape[1]
        trg_sub_mask = torch.tril(torch.ones((tl, tl), device=self.device)).bool()
        return trg_pad_mask & trg_sub_mask
    def forward(self, src, trg):
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        enc_src = self.encoder(src, src_mask)
        return self.decoder(trg, enc_src, trg_mask, src_mask)


# ==================== BUILD & LOAD MODEL ====================
print("Loading model...")

# Read actual params from the checkpoint itself
state = torch.load('best_model.pt', map_location=device, weights_only=True)

# Infer architecture from saved weights
actual_hid_dim = state['encoder.tok_embedding.weight'].shape[1]  # 128
actual_n_layers = max(int(k.split('.')[2]) for k in state if k.startswith('encoder.layers.')) + 1  # 2
actual_pf_dim = state['encoder.layers.0.feedforward.fc1.weight'].shape[0]  # 256
actual_n_heads = 4  # must match training

print(f"  Detected from checkpoint: HID={actual_hid_dim}, LAYERS={actual_n_layers}, PF={actual_pf_dim}")

cross_attn_class = GeneralMultiHeadAttention if best_attn_type == "general" else AdditiveMultiHeadAttention

enc = Encoder(p['input_dim'], actual_hid_dim, actual_n_layers, actual_n_heads,
              actual_pf_dim, p['dropout'], device)
dec = Decoder(p['output_dim'], actual_hid_dim, actual_n_layers, actual_n_heads,
              actual_pf_dim, p['dropout'], device, cross_attn_class)
model = Seq2SeqTransformer(enc, dec, PAD_IDX, PAD_IDX, device).to(device)
model.load_state_dict(state)
model.eval()
print(f"✅ Loaded: {best_name}")


# ==================== TRANSLATION ====================
def translate(sentence, max_len=50):
    model.eval()
    tokens = tokenize_en(sentence)
    src_indices = [SOS_IDX] + [src_stoi.get(t, UNK_IDX) for t in tokens] + [EOS_IDX]
    src_tensor = torch.tensor(src_indices, dtype=torch.long).unsqueeze(0).to(device)

    src_mask = model.make_src_mask(src_tensor)
    with torch.no_grad():
        enc_src = model.encoder(src_tensor, src_mask)

    trg_indices = [SOS_IDX]
    for _ in range(max_len):
        trg_tensor = torch.tensor(trg_indices, dtype=torch.long).unsqueeze(0).to(device)
        trg_mask = model.make_trg_mask(trg_tensor)
        with torch.no_grad():
            output, _ = model.decoder(trg_tensor, enc_src, trg_mask, src_mask)
        pred = output[:, -1, :].argmax(dim=-1).item()
        trg_indices.append(pred)
        if pred == EOS_IDX:
            break

    return ' '.join([trg_itos[i] for i in trg_indices[1:]
                     if i not in (SOS_IDX, EOS_IDX, PAD_IDX)])


def translate_for_app(english_text):
    if not english_text.strip():
        return "कृपया अंग्रेजी वाक्य लेख्नुहोस्। (Please enter a sentence.)"
    try:
        result = translate(english_text)
        return result or "(empty translation)"
    except Exception as e:
        return f"Error: {str(e)}"


# ==================== GRADIO UI ====================
demo = gr.Interface(
    fn=translate_for_app,
    inputs=gr.Textbox(label="English Input", placeholder="Type an English sentence...", lines=3),
    outputs=gr.Textbox(label="Nepali Translation (नेपाली अनुवाद)", lines=3),
    title="🇬🇧 → 🇳🇵 English to Nepali Machine Translation",
    description=f"Transformer with {best_name} | Trained on GNOME v1 (OPUS) English-Nepali corpus",
    examples=[
        ["Save the file."],
        ["Click the button."],
        ["Enter your password."],
        ["Open the settings."],
        ["What is your name?"],
    ],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)