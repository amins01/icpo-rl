def format_reasoning_prompt(tokenizer, task: str, answer_example: str = ""):
    """
    Generate a reasoning prompt for a task
    """
    example = f", for example <answer>{answer_example}</answer>" if answer_example else ""
    chat = [
      {"role": "system", "content": f"You are given a problem. Think about the problem step by step between <think> </think> tags. Then, only provide your final answer between <answer> </answer> tags{example}"},
      {"role": "user", "content": task},
    ]
    return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)