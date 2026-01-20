# Persian Poetry Generator | شاعر فارسی

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Transformers](https://img.shields.io/badge/Transformers-4.36+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**A deep learning model that generates classical Persian (Farsi) poetry**

[Demo](#demo) • [Installation](#installation) • [Training](#training) • [Deployment](#deployment)

</div>

---

## Overview

This project fine-tunes the **mGPT-1.3B-persian** model on a corpus of classical Persian poetry to generate new poems in the style of master poets like Hafez, Saadi, Rumi, and Ferdowsi.

### Features

- **Topic-based Generation**: Enter keywords like عشق (love), طبیعت (nature), می (wine)
- **Verse Continuation**: Provide an opening verse and the model continues the poem
- **48 Classical Poets**: Trained on works of Hafez, Saadi, Moulavi, Ferdowsi, Khayyam, Attar, and more
- **RTL Web Interface**: Proper right-to-left display for Persian text
- **Efficient Training**: Uses LoRA + 8-bit quantization to train on consumer GPUs

## Sample Output

**Topic:** عشق (Love)

<div dir="rtl">

```
ز عشق تو دل من خون شد ای نگار
که جز تو کس ندارم در این دیار
به یاد روی تو شب تا سحر نخفتم
ز بس که آتش عشقت زد در کنار
```

</div>

## Project Structure

```
persian-poetry-generator/
├── data/                          # Raw poetry corpus (48 poets, ~120MB)
│   ├── hafez_norm.txt
│   ├── saadi_norm.txt
│   ├── moulavi_norm.txt
│   └── ...
├── processed_data/                # Formatted training data
│   ├── train.json                 # 144,514 training samples
│   ├── val.json                   # 7,607 validation samples
│   └── special_tokens.json
├── prepare_data.py                # Data preprocessing script
├── persian_poet_training.ipynb    # Training notebook (Google Colab)
├── app.py                         # Gradio web interface
├── requirements.txt               # Dependencies
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/persian-poetry-generator.git
cd persian-poetry-generator

# Install dependencies
pip install -r requirements.txt
```

## Training

### Prerequisites
- Google Colab Pro (V100 GPU) or local GPU with 16GB+ VRAM
- ~6-10 hours training time

### Steps

1. **Open the training notebook in Google Colab**
   - Upload `persian_poet_training.ipynb` to [Google Colab](https://colab.research.google.com)
   - Change runtime to GPU: Runtime → Change runtime type → V100/A100

2. **Upload training data**
   - Upload `processed_data/train.json` and `processed_data/val.json`

3. **Run training**
   - Execute all cells in the notebook
   - Training uses LoRA + 8-bit quantization for memory efficiency

4. **Save model**
   - Model will be saved and can be pushed to Hugging Face Hub

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | ai-forever/mGPT-1.3B-persian |
| Method | LoRA + 8-bit quantization |
| Batch Size | 2 (effective: 16 with accumulation) |
| Learning Rate | 2e-4 |
| Epochs | 3 |
| Max Length | 512 tokens |

## Deployment

### Hugging Face Spaces (Recommended)

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select **Gradio** as the SDK
3. Upload `app.py` and `requirements.txt`
4. Update `MODEL_REPO` in `app.py` to your model path
5. Space deploys automatically!

### Local Deployment

```bash
# Install dependencies
pip install gradio transformers torch accelerate

# Update MODEL_REPO in app.py, then run:
python app.py
```

## Data Sources

The training corpus includes works from 48 classical Persian poets:

| Poet | Verses | Poet | Verses |
|------|--------|------|--------|
| عطار (Attar) | 190,439 | فردوسی (Ferdowsi) | 99,217 |
| جامی (Jami) | 66,192 | بیدل (Bidel) | 64,665 |
| مولوی (Rumi) | 52,956 | سنایی (Sanaee) | 51,977 |
| حافظ (Hafez) | 9,435 | سعدی (Saadi) | 31,377 |
| خیام (Khayyam) | 1,286 | ... | ... |

**Total:** ~1.8 million verses, ~120MB of text

Data source: [Word2vec-on-Farsi-Literature](https://github.com/amnghd/Word2vec-on-Farsi-Literature)

## Usage Examples

### Python API

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model
model = AutoModelForCausalLM.from_pretrained("YOUR_USERNAME/persian-poet-generator")
tokenizer = AutoTokenizer.from_pretrained("YOUR_USERNAME/persian-poet-generator")

# Generate poem about love
prompt = "<|topic|>عشق<|startofpoem|>"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.8, do_sample=True)
print(tokenizer.decode(outputs[0]))

# Continue a verse
prompt = "<|continue|>بشنو این نی چون شکایت می کند<|startofpoem|>"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.8, do_sample=True)
print(tokenizer.decode(outputs[0]))
```

### Special Tokens

| Token | Purpose |
|-------|---------|
| `<\|topic\|>` | Marks the start of a topic |
| `<\|continue\|>` | Marks verse continuation mode |
| `<\|startofpoem\|>` | Marks the start of generated poem |
| `<\|endofpoem\|>` | Marks the end of generated poem |

## Model Architecture

- **Base Model:** [ai-forever/mGPT-1.3B-persian](https://huggingface.co/ai-forever/mGPT-1.3B-persian)
- **Parameters:** 1.3 billion
- **Fine-tuning:** LoRA (Low-Rank Adaptation)
- **Quantization:** 8-bit (bitsandbytes)

## Limitations

- May generate repetitive verses at low temperatures
- Quality varies with generation parameters
- Best suited for ghazal and classical poetry styles
- May occasionally mix styles from different poets

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Poetry corpus from [amnghd/Word2vec-on-Farsi-Literature](https://github.com/amnghd/Word2vec-on-Farsi-Literature)
- Base model by [AI-Forever](https://huggingface.co/ai-forever)
- Built with [Hugging Face Transformers](https://huggingface.co/transformers)

---

<div align="center">

**با عشق ساخته شده** ❤️

Made with love for Persian literature

</div>
