output_file = "generated_data.txt"
num_samples = 8
labels = {
    "hatemail": 0,
    "fanmail": 1,
}
prompt_parts = {
    "instruction": "Write a {category} message between 10 and 20 words.",
    "rules": (
        "Do not include any names or introductions. "
        "Use only lowercase letters. "
        "Do not include quotation marks or punctuation."
    ),
    "hatemail": "For hatemail, write a message that expresses dislike, criticism, or insult.",
    "fanmail": "For fanmail, write a message that expresses admiration, praise, or support.",
}
generation = {
    "max_new_tokens": 200,
    "temperature": 0.8,
    "top_p": 0.9,
    "do_sample": True,
}


