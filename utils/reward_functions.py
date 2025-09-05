import re
import torch
import pandas as pd
import wandb
from collections import defaultdict

# TODO: verifier => bool, reward => num

def _check_reasoning_format(completion):
    pattern = r"^<think>([^<]*(?:<(?!/?(?:think|answer)>)[^<]*)*)<\/think>\s*<answer>([^<]*(?:<(?!/?(?:think|answer)>)[^<]*)*)<\/answer>\s*$"
    return bool(re.match(pattern, completion))

def _check_countdown_answer_correctness(completion, ground_truth, numbers):
    try:
        # completion = "<think>" + completion
        match = re.search(r"<answer>(.*?)<\/answer>", completion, re.DOTALL)
        if match is None:
            return 0.0

        equation = match.group(1).strip()
        used_numbers = [int(n) for n in re.findall(r'\d+', equation)]

        if sorted(used_numbers) != sorted(numbers):
            return 0.0

        allowed_pattern = r'^[\d+\-*/().\s]+$'
        if not re.match(allowed_pattern, equation):
            return 0.0

        result = eval(equation, {"__builtins__": None}, {})

        if abs(float(result) - float(ground_truth)) < 1e-5:
            return 1.0
        else:
            return 0.0
    except Exception as e:
        return 0.0

def _check_math_answer_correctness(completion, ground_truth):
    try:
        # completion = "<think>" + completion
        answer_match = re.search(r"<answer>(.*?)<\/answer>", completion, re.DOTALL)
        if answer_match is None:
            return 0.0

        full_answer = answer_match.group(1).strip()

        def normalize_answer(answer):
            answer = str(answer).strip()
            answer = re.sub(r"\s+", "", answer)
            # TODO: fix multiple numbers case => "It will take 3 hours to ..., covering a distance of 330 kilometers at a speed of 110 kilometers per hour"
            numerical_match = re.search(r"[-+]?\d*\.?\d+", answer)
            if numerical_match:
                return float(numerical_match.group(0))
            # If no number, return stripped text as fallback
            return answer.lower()

        normalized_answer = normalize_answer(full_answer)
        normalized_ground_truth = normalize_answer(ground_truth)

        return float(normalized_answer == normalized_ground_truth)
    except Exception as e:
        return 0.0

def _check_answer_correctness(completion, ground_truth, dataset, **kwargs):
    if dataset == "countdown":
        return _check_countdown_answer_correctness(completion, ground_truth, kwargs["nums"])
    elif dataset in ["gsm8k", "aime"]:
        return _check_math_answer_correctness(completion, ground_truth)

    raise Exception(f"Unsupported dataset {dataset}")

def reasoning_format_reward(completions, **kwargs):
    r"""
    Reward function for reasoning format (`<think>...</think>\n<answer>...</answer>`)
    """
    return [float(_check_reasoning_format(content)) for content in completions]

def aime_gsm8k_answer_correctness_reward(completions, ground_truth, **kwargs):
    r"""
    Reward function for the correctness (based on AIME or GSM8k ground truth) of the answer (in the `<answer> </answer>` tags)
    """
    rewards = []

    for completion, gt in zip(completions, ground_truth):
        def normalize_answer(answer):
            answer = str(answer)
            # Extract numerical value and relevant text
            match = re.search(r"[-+]?\d*\.?\d+", answer)
            if match:
                return float(match.group(0))
            # If no number, return stripped text as fallback
            return answer.strip().lower()

        # Extract and normalize answers
        response_match = re.search(r"Final answer:\s*(.+)", completion, re.IGNORECASE)
        if response_match:
            response_answer = normalize_answer(response_match.group(1))
        else:
            response_answer = normalize_answer(completion)

        ground_truth_answer = normalize_answer(gt)

        # Compare normalized answers
        rewards.append(float(response_answer == ground_truth_answer))

    return rewards

def answer_correctness_reward(completions, ground_truth, **kwargs):
    """
    Reward function for the correctness of the answer (in the `<answer> </answer>` tags)
    """
    dataset = kwargs.pop("dataset")
    rewards = []
    for completion, gt, ds, *other_vals in zip(completions, ground_truth, dataset, *kwargs.values()):
        kwarg_dict = dict(zip(kwargs.keys(), other_vals))
        reward = _check_answer_correctness(completion, gt, ds, **kwarg_dict)
        rewards.append(reward)

    return rewards

def iterative_answer_correctness_reward(
    completions,
    ground_truth,
    **kwargs):
    """
    Reward function for ICPO iterative correctness
    """
    prompts, original_prompt_completion_ids, trainers, \
    datasets, correction_incentives, correction_steps = (
        kwargs.pop("prompts"),
        kwargs.pop("all_prompt_completion_ids"),
        kwargs.pop("trainers"),
        kwargs.pop("dataset"),
        kwargs.pop("correction_incentive"),
        kwargs.pop("correction_steps")
    ) # TODO: clean up
    original_prompt_completion_ids = original_prompt_completion_ids.clone()
    rewards = []
    correction_count = 0
    successful_corrections_count = 0
    valid_corrected_prompt_completion_ids = {}
    max_prompt_completion_length = 0
    correction_logs = defaultdict(list)
    new_prompt_completion_ids = []
    correction_masks = []

    # TODO: parallelize
    for i, (prompt, completion, prompt_completion_ids, gt, trainer, dataset, correction_incentive, k, *other_vals) in enumerate(
        zip(prompts, completions, original_prompt_completion_ids, ground_truth, trainers, datasets, correction_incentives, correction_steps, *kwargs.values())
    ):
        reward = 0.0
        correction_start = -1
        kwarg_dict = dict(zip(kwargs.keys(), other_vals))
        answer_correct = _check_answer_correctness(completion, gt, dataset, **kwarg_dict)

        if answer_correct:
            reward = 1.0
        elif _check_reasoning_format(completion):
            for j in range(k):
                reasoning_match = re.search(r"<think>(.*?)</think>", completion, re.DOTALL)
                prev_reasoning = "<think>" + reasoning_match.group(1)

                correction_prompt = {"prompt": prompt + prev_reasoning + correction_incentive}

                generation_out = trainer.generate_completions(
                    [correction_prompt], only_return_model_output=True, allow_truncation=False
                )

                if generation_out is None:
                    break

                correction_prompt_ids, corrected_prompt_completion_ids, corrected_completion = generation_out

                corrected_completion = prev_reasoning + correction_incentive + corrected_completion[0]
                correction_count += 1

                correction_logs["step"].append(trainer.state.global_step + 1)
                correction_logs["correction_prompt"].append(correction_prompt["prompt"])
                correction_logs["corrected_completion"].append(corrected_completion)
                correction_logs["correction_attempt"].append(j + 1)

                answer_correct = _check_answer_correctness(corrected_completion, gt, dataset, **kwarg_dict)
                format_correct = _check_reasoning_format(corrected_completion)

                # TODO: clean up
                if answer_correct and format_correct:
                    correction_logs["retained"].append(1)
                    correction_logs["succeeded"].append(1)
                    successful_corrections_count += 1
                    
                    completion = corrected_completion
                    prompt_completion_ids = corrected_prompt_completion_ids[0]
                    valid_corrected_prompt_completion_ids[i] = prompt_completion_ids

                    correction_start = correction_prompt_ids.size(1)
                    # reward = 1.0
                    break
                elif format_correct:
                    correction_logs["retained"].append(1)

                    completion = corrected_completion
                    prompt_completion_ids = corrected_prompt_completion_ids[0]
                    valid_corrected_prompt_completion_ids[i] = prompt_completion_ids
                else:
                    correction_logs["retained"].append(0)
                
                correction_logs["succeeded"].append(0)

        sample_mask = torch.zeros(prompt_completion_ids.shape[0], dtype=torch.float32, device=prompt_completion_ids.device)
        # if correction succeeded
        if correction_start > 0:
            # find correction end
            correction_end = -1
            for i in range(prompt_completion_ids.shape[0] - 1, -1, -1):
                if prompt_completion_ids[i].item() not in [trainer.processing_class.eos_token_id, trainer.processing_class.pad_token_id]:
                    correction_end = i
                    break
            
            # create correction mask 
            if correction_start < correction_end:
                sample_mask[correction_start:correction_end + 1] = 1.0
        correction_masks.append(sample_mask)

        max_prompt_completion_length = max(max_prompt_completion_length, prompt_completion_ids.size(0))
        new_prompt_completion_ids.append(prompt_completion_ids)
        rewards.append(reward)

    # log corrections
    if correction_count > 0:
        df = pd.DataFrame(correction_logs)
        if not hasattr(trainer, "corrections_history"):
            trainer.corrections_history = df
        else:
            trainer.corrections_history = pd.concat([trainer.corrections_history, df])

        if wandb.run is not None and trainer.accelerator.is_main_process:
            wandb.log({"corrections": wandb.Table(dataframe=trainer.corrections_history)})

    trainer._metrics["corrections"].append(correction_count)
    trainer._metrics["successful_corrections"].append(successful_corrections_count)

    # rebuild padded prompt_completion_ids tensor if necessary
    if correction_count > 0:
        new_tensor = torch.full(
            (original_prompt_completion_ids.size(0), max_prompt_completion_length),
            fill_value=trainer.processing_class.eos_token_id,
            dtype=original_prompt_completion_ids.dtype,
            device=original_prompt_completion_ids.device
        )

        for i, ids in enumerate(new_prompt_completion_ids):
            new_tensor[i, :ids.size(0)] = ids

        new_prompt_completion_ids = new_tensor
    else:
        new_prompt_completion_ids = original_prompt_completion_ids

    new_correction_mask = torch.full(
        (len(correction_masks), max_prompt_completion_length),
        fill_value=0.0,
        dtype=correction_masks[0].dtype,
        device=correction_masks[0].device
    )
    for i, mask in enumerate(correction_masks):
        new_correction_mask[i, :mask.size(0)] = mask

    return rewards, new_prompt_completion_ids, new_correction_mask
