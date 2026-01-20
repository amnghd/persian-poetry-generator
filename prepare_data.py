"""
Persian Poetry Data Preparation Script
Prepares the poetry corpus for fine-tuning mGPT on Persian poetry generation.
"""

import os
import random
import json
from pathlib import Path
from typing import List, Tuple

# Special tokens for the model
SPECIAL_TOKENS = {
    "start_poem": "<|startofpoem|>",
    "end_poem": "<|endofpoem|>",
    "topic": "<|topic|>",
    "continue": "<|continue|>",
    "pad": "<|pad|>",
}

# Common Persian poetry topics/themes for labeling
POETRY_TOPICS = [
    "عشق",      # Love
    "عرفان",    # Mysticism
    "طبیعت",    # Nature
    "می",       # Wine
    "غم",       # Sorrow
    "شادی",     # Joy
    "وطن",      # Homeland
    "دوست",     # Friend/Beloved
    "خدا",      # God
    "زندگی",    # Life
    "مرگ",      # Death
    "بهار",     # Spring
    "گل",       # Flower
    "بلبل",     # Nightingale
    "ساقی",     # Cupbearer
    "شب",       # Night
    "صبح",      # Morning
    "دل",       # Heart
    "چشم",      # Eyes
    "زلف",      # Hair/Tresses
]


def load_poetry_files(data_dir: str) -> dict:
    """Load all poetry files from the data directory."""
    poetry_data = {}
    data_path = Path(data_dir)

    for file_path in data_path.glob("*_norm.txt"):
        poet_name = file_path.stem.replace("_norm", "")

        # Skip the whole corpus file - we'll use individual poets
        if poet_name == "whole_farsi_corpus":
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # Clean lines - remove empty lines and whitespace-only lines
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if line and len(line) > 2:  # Skip very short lines
                cleaned_lines.append(line)

        poetry_data[poet_name] = cleaned_lines
        print(f"Loaded {len(cleaned_lines)} verses from {poet_name}")

    return poetry_data


def extract_topic_from_verses(verses: List[str]) -> str:
    """
    Extract a likely topic from a set of verses based on keyword matching.
    Returns a random topic if no match found.
    """
    text = " ".join(verses)

    # Check for topic keywords in the verses
    for topic in POETRY_TOPICS:
        if topic in text:
            return topic

    # Return a random general topic if no specific match
    return random.choice(["شعر", "غزل", "دل", "عشق"])


def create_poem_samples(
    verses: List[str],
    min_verses: int = 4,
    max_verses: int = 16,
    overlap: int = 2
) -> List[Tuple[List[str], str]]:
    """
    Create poem samples from continuous verses.
    Returns list of (verses, topic) tuples.

    In classical Persian poetry:
    - Each beyt (couplet) has 2 misra (verses)
    - Ghazals typically have 5-15 beyts (10-30 verses)
    """
    samples = []
    i = 0

    while i < len(verses) - min_verses:
        # Randomly choose sample length (keep it even for complete beyts)
        num_verses = random.randrange(min_verses, min(max_verses, len(verses) - i) + 1, 2)

        sample_verses = verses[i:i + num_verses]
        topic = extract_topic_from_verses(sample_verses)

        samples.append((sample_verses, topic))

        # Move forward with some overlap for diversity
        i += num_verses - overlap

    return samples


def format_sample_for_training(
    verses: List[str],
    topic: str,
    mode: str = "topic"
) -> str:
    """
    Format a sample for training.

    Modes:
    - "topic": <|topic|>عشق<|startofpoem|>verse1\nverse2...<|endofpoem|>
    - "continue": <|continue|>first_verse<|startofpoem|>verse2\nverse3...<|endofpoem|>
    """
    poem_text = "\n".join(verses)

    if mode == "topic":
        return f"{SPECIAL_TOKENS['topic']}{topic}{SPECIAL_TOKENS['start_poem']}{poem_text}{SPECIAL_TOKENS['end_poem']}"
    elif mode == "continue":
        first_verse = verses[0]
        rest = "\n".join(verses[1:])
        return f"{SPECIAL_TOKENS['continue']}{first_verse}{SPECIAL_TOKENS['start_poem']}{rest}{SPECIAL_TOKENS['end_poem']}"
    else:
        # Plain format - just the poem
        return f"{SPECIAL_TOKENS['start_poem']}{poem_text}{SPECIAL_TOKENS['end_poem']}"


def prepare_dataset(
    data_dir: str,
    output_dir: str,
    train_ratio: float = 0.95,
    seed: int = 42
):
    """
    Prepare the full dataset for training.
    Creates train.json and val.json files.
    """
    random.seed(seed)

    print("Loading poetry files...")
    poetry_data = load_poetry_files(data_dir)

    all_samples = []

    print("\nCreating training samples...")
    for poet_name, verses in poetry_data.items():
        # Create samples from this poet's work
        poet_samples = create_poem_samples(verses)

        # Format samples - create both topic and continue variants
        for sample_verses, topic in poet_samples:
            # Topic-based sample (70% of samples)
            if random.random() < 0.7:
                formatted = format_sample_for_training(sample_verses, topic, mode="topic")
            # Continuation-based sample (30% of samples)
            else:
                formatted = format_sample_for_training(sample_verses, topic, mode="continue")

            all_samples.append({
                "text": formatted,
                "poet": poet_name,
                "topic": topic,
                "num_verses": len(sample_verses)
            })

    print(f"Total samples created: {len(all_samples)}")

    # Shuffle and split
    random.shuffle(all_samples)
    split_idx = int(len(all_samples) * train_ratio)

    train_samples = all_samples[:split_idx]
    val_samples = all_samples[split_idx:]

    print(f"Training samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save as JSON files
    train_file = output_path / "train.json"
    val_file = output_path / "val.json"

    with open(train_file, "w", encoding="utf-8") as f:
        json.dump(train_samples, f, ensure_ascii=False, indent=2)

    with open(val_file, "w", encoding="utf-8") as f:
        json.dump(val_samples, f, ensure_ascii=False, indent=2)

    print(f"\nSaved training data to {train_file}")
    print(f"Saved validation data to {val_file}")

    # Also save as plain text for simple training
    train_txt = output_path / "train.txt"
    val_txt = output_path / "val.txt"

    with open(train_txt, "w", encoding="utf-8") as f:
        for sample in train_samples:
            f.write(sample["text"] + "\n\n")

    with open(val_txt, "w", encoding="utf-8") as f:
        for sample in val_samples:
            f.write(sample["text"] + "\n\n")

    print(f"Saved plain text training data to {train_txt}")
    print(f"Saved plain text validation data to {val_txt}")

    # Save special tokens config
    tokens_file = output_path / "special_tokens.json"
    with open(tokens_file, "w", encoding="utf-8") as f:
        json.dump(SPECIAL_TOKENS, f, ensure_ascii=False, indent=2)

    print(f"Saved special tokens to {tokens_file}")

    # Print sample output
    print("\n" + "="*50)
    print("Sample training examples:")
    print("="*50)
    for i in range(min(3, len(train_samples))):
        print(f"\n--- Sample {i+1} ---")
        print(train_samples[i]["text"][:500] + "...")

    return train_samples, val_samples


if __name__ == "__main__":
    # Paths
    DATA_DIR = "/Users/aminghd/farsi poem generator/data"
    OUTPUT_DIR = "/Users/aminghd/farsi poem generator/processed_data"

    # Run preparation
    train_data, val_data = prepare_dataset(DATA_DIR, OUTPUT_DIR)

    print("\n" + "="*50)
    print("Data preparation complete!")
    print("="*50)
    print(f"\nNext steps:")
    print("1. Upload the processed_data folder to Google Colab")
    print("2. Run the training notebook (persian_poet_training.ipynb)")
