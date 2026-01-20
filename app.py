"""
Persian Poetry Generator - Gradio Web Interface
Deploy on Hugging Face Spaces

Usage:
1. Upload to HF Spaces with Gradio SDK
2. Update MODEL_REPO to your model's path
"""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Configuration - UPDATE THIS to your model repo!
MODEL_REPO = "YOUR_USERNAME/persian-poet-generator"

# Load model and tokenizer
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_REPO,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
print("Model loaded!")

# Special tokens
START_TOKEN = "<|startofpoem|>"
END_TOKEN = "<|endofpoem|>"
TOPIC_TOKEN = "<|topic|>"
CONTINUE_TOKEN = "<|continue|>"


def generate_poem(
    input_text: str,
    mode: str,
    max_verses: int,
    temperature: float,
    top_p: float,
) -> str:
    """
    Generate Persian poetry based on input.

    Args:
        input_text: Topic keywords or opening verse
        mode: "topic" or "continue"
        max_verses: Maximum number of verses to generate
        temperature: Creativity (0.1-1.5)
        top_p: Nucleus sampling parameter
    """
    if not input_text.strip():
        return "لطفا موضوع یا مصرع اول را وارد کنید"  # Please enter a topic or first verse

    # Prepare prompt based on mode
    if mode == "موضوع (Topic)":
        prompt = f"{TOPIC_TOKEN}{input_text.strip()}{START_TOKEN}"
    else:  # Continuation mode
        prompt = f"{CONTINUE_TOKEN}{input_text.strip()}{START_TOKEN}"

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Get end token id
    end_token_id = tokenizer.encode(END_TOKEN, add_special_tokens=False)
    end_token_id = end_token_id[0] if end_token_id else tokenizer.eos_token_id

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_verses * 30,  # ~30 tokens per verse
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=end_token_id,
            repetition_penalty=1.1,
        )

    # Decode
    generated = tokenizer.decode(outputs[0], skip_special_tokens=False)

    # Clean up output
    # Remove the prompt tokens and extract just the poem
    if START_TOKEN in generated:
        poem = generated.split(START_TOKEN)[-1]
    else:
        poem = generated

    # Remove end token and anything after
    if END_TOKEN in poem:
        poem = poem.split(END_TOKEN)[0]

    # Clean up any remaining special tokens
    for token in [TOPIC_TOKEN, CONTINUE_TOKEN, "<|pad|>", "<|endoftext|>"]:
        poem = poem.replace(token, "")

    return poem.strip()


def format_poem_rtl(poem: str) -> str:
    """Format poem with proper RTL styling."""
    lines = poem.strip().split("\n")
    formatted_lines = []
    for line in lines:
        line = line.strip()
        if line:
            formatted_lines.append(line)

    # Join with newlines
    return "\n".join(formatted_lines)


# Example topics and verses
EXAMPLE_TOPICS = [
    "عشق",      # Love
    "می و ساقی",  # Wine and cupbearer
    "طبیعت",    # Nature
    "غم و اندوه",  # Sorrow
    "بهار",     # Spring
    "عرفان",    # Mysticism
    "وطن",      # Homeland
    "دوست",     # Friend
]

EXAMPLE_VERSES = [
    "بشنو این نی چون شکایت می کند",
    "الا یا ایها الساقی ادر کاسا و ناولها",
    "اگر آن ترک شیرازی به دست آرد دل ما را",
    "ای دل ار سیل فنا بنیاد هستی برکند",
]

# Custom CSS for RTL support
custom_css = """
.rtl-text {
    direction: rtl;
    text-align: right;
    font-family: 'Vazirmatn', 'B Nazanin', 'Tahoma', sans-serif;
    font-size: 18px;
    line-height: 2;
}
.rtl-text textarea {
    direction: rtl;
    text-align: right;
    font-family: 'Vazirmatn', 'B Nazanin', 'Tahoma', sans-serif;
}
.poem-output {
    background-color: #f8f4e8;
    padding: 20px;
    border-radius: 10px;
    border: 2px solid #d4a574;
    white-space: pre-wrap;
}
"""

# Create Gradio interface
with gr.Blocks(css=custom_css, title="شاعر فارسی - Persian Poet") as demo:
    gr.Markdown(
        """
        # شاعر فارسی | Persian Poetry Generator

        این مدل شعر فارسی کلاسیک تولید می‌کند. می‌توانید موضوعی وارد کنید یا مصرع اول را بنویسید.

        *This model generates classical Persian poetry. Enter a topic or opening verse.*
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            # Input mode selection
            mode = gr.Radio(
                choices=["موضوع (Topic)", "ادامه مصرع (Continue)"],
                value="موضوع (Topic)",
                label="حالت / Mode",
            )

            # Input text
            input_text = gr.Textbox(
                label="موضوع یا مصرع اول / Topic or Opening Verse",
                placeholder="مثال: عشق، می، طبیعت",
                lines=2,
                elem_classes=["rtl-text"],
                rtl=True,
            )

            # Generation parameters
            with gr.Accordion("تنظیمات / Settings", open=False):
                max_verses = gr.Slider(
                    minimum=4,
                    maximum=20,
                    value=8,
                    step=2,
                    label="تعداد ابیات / Number of Verses",
                )
                temperature = gr.Slider(
                    minimum=0.1,
                    maximum=1.5,
                    value=0.8,
                    step=0.1,
                    label="خلاقیت / Temperature",
                )
                top_p = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.9,
                    step=0.05,
                    label="Top-p",
                )

            # Generate button
            generate_btn = gr.Button("تولید شعر / Generate Poem", variant="primary")

        with gr.Column(scale=1):
            # Output
            output = gr.Textbox(
                label="شعر تولید شده / Generated Poem",
                lines=15,
                elem_classes=["rtl-text", "poem-output"],
                rtl=True,
            )

    # Examples
    gr.Markdown("### نمونه‌ها / Examples")

    with gr.Row():
        with gr.Column():
            gr.Markdown("**موضوعات / Topics:**")
            for topic in EXAMPLE_TOPICS[:4]:
                gr.Button(topic, size="sm").click(
                    fn=lambda t=topic: t,
                    outputs=input_text,
                ).then(
                    fn=lambda: "موضوع (Topic)",
                    outputs=mode,
                )

        with gr.Column():
            gr.Markdown("**مصرع‌های معروف / Famous Verses:**")
            for verse in EXAMPLE_VERSES[:2]:
                gr.Button(verse[:30] + "...", size="sm").click(
                    fn=lambda v=verse: v,
                    outputs=input_text,
                ).then(
                    fn=lambda: "ادامه مصرع (Continue)",
                    outputs=mode,
                )

    # Connect generate button
    generate_btn.click(
        fn=generate_poem,
        inputs=[input_text, mode, max_verses, temperature, top_p],
        outputs=output,
    )

    # Footer
    gr.Markdown(
        """
        ---
        ### درباره / About

        این مدل بر روی آثار شاعران بزرگ فارسی آموزش دیده است:
        حافظ، سعدی، مولوی، فردوسی، خیام، عطار و بسیاری دیگر.

        *Trained on classical Persian poetry from Hafez, Saadi, Rumi, Ferdowsi, Khayyam, Attar, and many more.*

        **Model:** Fine-tuned mGPT-1.3B-persian
        """
    )

# Launch
if __name__ == "__main__":
    demo.launch()
