# Transformer Machine Translation - English to Nepali

This project implements a Transformer-based Neural Machine Translation system translating English to Nepali (नेपाली), experimenting with General and Additive (Bahdanau) attention mechanisms.

## Prerequisite
- Go inside `A3` folder
- First run the jupyter notebook (`main.ipynb`) to train the model and generate the model files
- The trained models will be saved in the `models/` directory:
  - `general_attention.pt` - General Attention model weights
  - `additive_attention.pt` - Additive Attention model weights
- The app artifacts will be saved in the `code/` directory:
  - `config.pt` - Vocabulary and model configuration
  - `best_model.pt` - Best performing model weights
- Use those models from `app.py` to run the UI

## To Run the App
- Go inside `A3/code` folder
- Run `python app.py`
- Go to `http://localhost:7860` on the browser of your choice

## Model Configuration

| Parameter | Value |
|-----------|-------|
| Source Vocabulary Size | 4,850 |
| Target Vocabulary Size | 6,868 |
| Hidden Dimension | 128 |
| Encoder Layers | 2 |
| Decoder Layers | 2 |
| Attention Heads | 4 |
| Feedforward Dimension | 256 |
| Dropout Rate | 0.1 |
| Learning Rate | 0.0005 |
| Batch Size | 32 |
| Number of Epochs | 10 |
| General Attention Params | 3,074,004 |
| Additive Attention Params | 3,078,164 |

## Dataset

**Source:** GNOME v1 English–Nepali Parallel Corpus from [OPUS Repository](https://opus.nlpl.eu/)

The corpus consists of aligned English and Nepali sentence pairs from GNOME software localization, stored in two files (`GNOME.en-ne.en` and `GNOME.en-ne.ne`) where each line corresponds to one translation pair. A random subset of 30,000 pairs was sampled for training.

| Split | Number of Pairs |
|-------|-----------------|
| Train | ~24,000 |
| Validation | ~3,000 |
| Test | ~3,000 |
| **Total** | **~30,000** |

**Credit:** Tiedemann, J. (2012). "Parallel Data, Tools and Interfaces in OPUS." *LREC 2012*. | GNOME Localization Project: https://l10n.gnome.org/

## Preprocessing

| Step | English | Nepali (नेपाली) |
|------|---------|-----------------|
| Tokenization | spaCy (`en_core_web_sm`) | Regex-based (whitespace + Devanagari punctuation) |
| Normalization | Lowercasing | Indic NLP Library (DevanagariNormalizer) + NFKC |
| Special Tokens | `<unk>`, `<pad>`, `<sos>`, `<eos>` | Same |
| Min Frequency | 2 | 2 |
| Max Length | 50 tokens | 50 tokens |

## Attention Mechanisms

### General Attention (Luong, 2015)
$$e_i = s^T h_i$$

Unscaled dot product between decoder state and encoder hidden states. Efficient with no extra learnable parameters.

### Additive Attention (Bahdanau, 2015)
$$e_i = v^T \tanh(W_1 h_i + W_2 s)$$

Learnable feedforward scoring network. More expressive with additional parameters (W1, W2, v per head).

### Architecture Design
- **Encoder self-attention:** Standard Scaled Dot-Product Attention (unchanged between models)
- **Decoder self-attention:** Standard Scaled Dot-Product Attention (unchanged between models)
- **Decoder cross-attention:** Configurable — either General or Additive (the experimental variable)

## Training Results

Both models were trained for 10 epochs under identical conditions (Adam optimizer, lr=0.0005, gradient clipping=1.0).

### General Attention Training

| Epoch | Train Loss | Train PPL | Val Loss | Val PPL |
|-------|-----------|-----------|----------|---------|
| 1 | 5.560 | 259.83 | 4.443 | 85.03 |
| 2 | 4.209 | 67.27 | 3.539 | 34.43 |
| 3 | 3.281 | 26.61 | 2.952 | 19.15 |
| 4 | 2.558 | 12.92 | 2.580 | 13.20 |
| 5 | 2.021 | 7.54 | 2.350 | 10.48 |
| 6 | 1.620 | 5.05 | 2.227 | 9.27 |
| 7 | 1.324 | 3.76 | 2.143 | 8.53 |
| 8 | 1.119 | 3.06 | **2.129** | **8.40** |
| 9 | 0.957 | 2.60 | 2.181 | 8.85 |
| 10 | 0.843 | 2.32 | 2.142 | 8.52 |

### Additive Attention Training

| Epoch | Train Loss | Train PPL | Val Loss | Val PPL |
|-------|-----------|-----------|----------|---------|
| 1 | 5.377 | 216.39 | 4.173 | 64.88 |
| 2 | 3.867 | 47.79 | 3.271 | 26.34 |
| 3 | 2.903 | 18.23 | 2.694 | 14.79 |
| 4 | 2.198 | 9.01 | 2.361 | 10.61 |
| 5 | 1.701 | 5.48 | 2.201 | 9.03 |
| 6 | 1.355 | 3.88 | 2.124 | 8.36 |
| 7 | 1.123 | 3.07 | 2.064 | 7.88 |
| 8 | 0.951 | 2.59 | **2.061** | **7.85** |
| 9 | 0.827 | 2.29 | 2.106 | 8.21 |
| 10 | 0.731 | 2.08 | 2.126 | 8.38 |

### Performance Comparison

| Attention | Train Loss | Train PPL | Val Loss | Val PPL | Test Loss | Test PPL | BLEU |
|-----------|-----------|-----------|----------|---------|-----------|----------|------|
| General | 0.8435 | 2.32 | 2.1423 | 8.52 | 2.1683 | 8.74 | 27.18 |
| **Additive** | **0.7311** | **2.08** | **2.1255** | **8.38** | **2.1251** | **8.37** | 24.19 |

**Best Model:** Additive Attention (Test Loss: 2.1251, Test PPL: 8.37)

## Translation Examples

| English Input | General Attention Output | Additive Attention Output |
|---------------|-------------------------|---------------------------|
| Save the file. | फाइल बचत गर्नुहोस् । | फाइल बचत गर्नुहोस् । |
| Click the button. | खबर संवादभित्र बटनहरु क्लिक गर्नुहोस् । | बटन क्लिक गर्नुहोस् । |
| Enter your password. | तपाईँको पासवर्ड प्रविष्ट गर्नुहोस् । | तपाईँको पासवर्ड प्रविष्ट गर्नुहोस् । |

*Note: Additive attention produces more concise translations (e.g., "Click the button" → "बटन क्लिक गर्नुहोस्" vs General's longer output with extra words). Both models handle domain-specific GNOME UI translations well.*

## Attention Maps

Attention heatmaps visualize how the decoder aligns source (English) tokens to target (Nepali) tokens. Bright cells indicate strong attention weights.

Key observations:
- Both models learn meaningful source-target alignments
- Technical terms show strong diagonal attention (e.g., "file" → "फाइल", "password" → "पासवर्ड")
- Additive attention shows more focused, cleaner alignment patterns
- Multi-head visualization reveals head specialization — some heads handle lexical mapping while others capture structural reordering (English SVO → Nepali SOV)

## Web Application Interface

### Features
- Clean, intuitive UI built with Gradio framework
- Real-time English to Nepali translation
- Pre-loaded example sentences for quick testing
- Deployed with the best-performing model (Additive Attention)

### User Interaction Flow
1. User enters an English sentence into the input field
2. Clicks translate (or presses Enter)
3. Model performs greedy decoding to generate Nepali translation
4. Translated text appears in the output field

### Important Notes
- The model is trained on GNOME software localization data
- Best results are achieved with software UI-related prompts (menus, dialogs, help text)
- Prompts outside the software domain may produce less accurate results

## Demo

### UI Screenshots

#### Initial State
![Initial UI State](images/image.png)

The application starts with a clean Gradio interface featuring:
- Input field for entering English text
- Output field for Nepali translation
- Pre-loaded example sentences for quick testing
- Soft theme with intuitive layout

#### Translation Demo
![Translation Demo](images/demo.gif)

After entering an English sentence and pressing Enter:
- Nepali translation appears in the output field
- Translation uses greedy decoding with the Additive Attention model
- Example sentences can be clicked for instant translation

## Observations and Analysis

### General Attention ($e_i = s^T h_i$)
- Faster training per epoch (~28s avg) due to fewer parameters
- Higher BLEU score (27.18) but slightly higher test loss
- Lack of scaling can cause sharper attention distributions
- Competitive performance despite architectural simplicity

### Additive Attention ($e_i = v^T \tanh(W_1 h_i + W_2 s)$)
- Slower training per epoch (~31s avg) due to extra W1, W2, v parameters
- Lower test loss (2.1251) and test PPL (8.37) — selected as best model
- The tanh non-linearity captures complex English→Nepali alignment patterns
- Particularly helpful for SOV word order reordering

### Key Takeaway
Additive attention achieved the lowest test loss and perplexity, making it the best choice for deployment. The expressiveness of the learnable feedforward scoring helps capture the structural differences between English (SVO) and Nepali (SOV) word order.

## Dependencies

```
torch
spacy
indic-nlp-library
sacrebleu
matplotlib
seaborn
gradio
```

## File Structure

```
A3/
├── code/
│   ├── app.py              # Gradio web application
│   ├── config.pt           # Vocabulary & model config
│   └── best_model.pt       # Best model weights (Additive)
├── models/
│   ├── general_attention.pt
│   └── additive_attention.pt
├── GNOME.en-ne.en          # English sentences
├── GNOME.en-ne.ne          # Nepali sentences
├── loss_comparison.png     # Training/validation loss plot
├── attention_heads_*.png   # Multi-head attention visualizations
├── main.ipynb              # Training notebook
└── README.md               # This file
```

## References

1. Vaswani, A., et al. (2017). "Attention Is All You Need." *NeurIPS*.
2. Bahdanau, D., et al. (2015). "Neural Machine Translation by Jointly Learning to Align and Translate." *ICLR*.
3. Luong, M.T., et al. (2015). "Effective Approaches to Attention-based Neural Machine Translation." *EMNLP*.
4. Chaudhari, S., et al. (2019). "An Attentive Survey of Attention Models." *arXiv:1904.02874*.
5. Tiedemann, J. (2012). "Parallel Data, Tools and Interfaces in OPUS." *LREC*.

## Tools & Attribution

| Tool | Purpose | Credit |
|------|---------|--------|
| [GNOME v1 / OPUS](https://opus.nlpl.eu/) | En-Ne parallel corpus | Jörg Tiedemann; GNOME l10n Project |
| [Indic NLP Library](https://github.com/anoopkunchukuttan/indic_nlp_library) | Devanagari normalization | Anoop Kunchukuttan |
| [spaCy](https://spacy.io/) | English tokenization | Explosion AI |
| [PyTorch](https://pytorch.org/) | Deep learning framework | Meta AI |
| [sacrebleu](https://github.com/mjpost/sacrebleu) | BLEU evaluation | Matt Post |
| [Gradio](https://gradio.app/) | Web application | Hugging Face |

---

**Author:** Anish Kayastha

**Course:** AT82.05 Artificial Intelligence: Natural Language Understanding  

**Assignment:** A3 - Make Your Own Machine Translation Language
