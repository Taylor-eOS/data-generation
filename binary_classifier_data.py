from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import random
import string
import settings

checkpoint = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
device = "cpu"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint).to(device)
model.eval()

with open(settings.output_file, "w", encoding="utf-8") as f:
    categories = list(settings.labels.keys())

    for _ in range(settings.num_samples):
        cat = random.choice(categories)

        specific_rule = settings.prompt_parts.get(cat, "")
        if specific_rule:
            specific_rule += " "

        full_prompt = (
            settings.prompt_parts["instruction"].format(category=cat) + " "
            + specific_rule
            + settings.prompt_parts["rules"]
        )

        chat = [{"role": "user", "content": full_prompt}]
        input_text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer.encode(input_text, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                inputs,
                **settings.generation
            )
        generated = tokenizer.decode(
            output_ids[0][inputs.shape[1]:],
            skip_special_tokens=True
        ).strip()

        generated = generated.lower()
        generated = generated.translate(str.maketrans("", "", string.punctuation))
        generated = " ".join(generated.split())
        if generated:
            label_id = settings.labels[cat]
            f.write(f"{generated}\t{label_id}\n")
            f.flush()
