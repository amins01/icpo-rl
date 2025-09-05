from collections import defaultdict
from typing import Any, Callable, Optional, Union
import torch
from accelerate.utils import broadcast_object_list, gather, gather_object
from datasets import Dataset, IterableDataset
from torch import nn
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    is_wandb_available,
)
from trl.trainer import GRPOConfig
from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import unwrap_model_for_generation
from trl.trainer.utils import pad
import importlib.util

if is_wandb_available():
    import wandb

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

spec = importlib.util.find_spec("trl.trainer.grpo_trainer")
unpatched_grpo_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unpatched_grpo_module)
OriginalGRPOTrainer = unpatched_grpo_module.GRPOTrainer

class ICPOTrainer(OriginalGRPOTrainer):
    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        val_steps: Optional[int] = None,
        val_funcs: Optional[list[Callable]] = None,
        val_batch_size: Optional[int] = 3,
        correction_bonus: Optional[int] = 0.5,
        debug: Optional[bool] = False
    ):
        super().__init__(
            model=model,
            processing_class=processing_class,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        self.correction_bonus = correction_bonus
        self.debug = debug

        self.validate = False
        if isinstance(val_steps, int) and isinstance(val_funcs, list):
            self.validate = True
            self.val_steps = val_steps * args.gradient_accumulation_steps
            self.val_funcs = val_funcs
            self.val_batch_size = val_batch_size
            print(f"Validation for {val_steps} steps, with a batch size of {val_batch_size} and {len(val_funcs)} functions")

        self.completion_step = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device

        # TODO: clean up
        # Generate completions
        prompt_completion_ids, completion_ids, prompts,\
            prompts_text, prompt_inputs, prompt_ids, prompt_mask = self.generate_completions(inputs)

        # Decode the generated completions
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        correction_masks = None
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, nn.Module):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = Trainer._prepare_inputs(self, reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                keys = [key for key in inputs[0] if key not in ["prompt", "completion"]]
                reward_kwargs = {key: [example[key] for example in inputs] for key in keys}

                output_reward_func = reward_func(
                    prompts=prompts,
                    completions=completions,
                    trainers=[self] * len(prompts),
                    all_prompt_completion_ids=prompt_completion_ids,
                    **reward_kwargs
                )

                if isinstance(output_reward_func, tuple) and len(output_reward_func) == 3:
                    output_reward_func, prompt_completion_ids, correction_masks = output_reward_func
                    completion_ids = prompt_completion_ids[:, prompt_ids.size(1):]
                    correction_masks = correction_masks[:, prompt_ids.size(1):]

                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B*G, P+C)

        # Compute completions logits
        logits_to_keep = completion_ids.size(1)
        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model, prompt_completion_ids, attention_mask, logits_to_keep
                )
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, logits_to_keep
                    )

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = gather(rewards_per_func)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).sum(dim=1)

        # Apply correction bonus to rewards
        token_rewards = rewards.unsqueeze(1).expand(-1, logits_to_keep)
        if correction_masks is not None:
            token_rewards = token_rewards + self.correction_bonus * correction_masks

        # Standardize the token-level rewards to compute per-token advantages.
        mean_token_rewards = token_rewards.mean()
        std_token_rewards = token_rewards.std()
        advantages = (token_rewards - mean_token_rewards) / (std_token_rewards + 1e-4)

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]

        # Log metrics, prompt, completions
        reward_func_names = []
        reward_per_func = rewards_per_func.mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):  # Module instead of PretrainedModel for compat with compiled models
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())
            reward_func_names.append(reward_func_name)

        sequence_rewards = (token_rewards * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)
        self._metrics["reward"].append(sequence_rewards.mean().item())
        self._metrics["reward_std"].append(sequence_rewards.std().item())

        self._metrics["total_input_tokens"].append(self.total_input_tokens)
        self._metrics["total_output_tokens"].append(self.total_output_tokens)

        if (
            self.log_completions
            and self.state.global_step % self.args.logging_steps == 0
            and "wandb" in self.args.report_to
        ):
            import pandas as pd

            table = {
                "step": [str(self.state.global_step + 1)] * len(rewards),
                "prompt": gather_object(prompts_text),
                "ground_truth": [inputs[0]["ground_truth"]] * len(rewards),
                "completion": gather_object(completions_text),
                **{name: rewards_per_func[:, j].tolist() for j, name in enumerate(reward_func_names)},
                "avg_reward": rewards.tolist(),
            }
            df = pd.DataFrame(table)

            if not hasattr(self, "completions_history"):
                self.completions_history = df
            else:
                self.completions_history = pd.concat([self.completions_history, df])

            if wandb.run is not None and self.accelerator.is_main_process:
                wandb.log({"completions": wandb.Table(dataframe=self.completions_history)})


        # TODO: fix patchy condition
        if self.validate and self.state.global_step != 0 and (
            self.completion_step == 0 or
            self.completion_step % self.val_steps == 0 or
            self.completion_step + 1 == self.args.max_steps * self.args.gradient_accumulation_steps
        ):
            self._validate_model()

        self.completion_step += 1

        if self.debug:
            torch.set_printoptions(profile="full")
            print("*"*50)
            print("Current global step", self.state.global_step)
            print("Current completion step", self.completion_step)
            print("Current val step", self.val_steps)
            print("prompt_ids", prompt_ids)
            print("prompt_mask", prompt_mask)
            print("completion_ids", completion_ids)
            print("completion_mask", completion_mask)
            print("ref_per_token_logps", ref_per_token_logps)
            print("token_rewards", token_rewards)
            print("advantages", advantages)
            print("*"*50)

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
        }

    def _validate_model(self):
        # TODO: separate/make callback
        import pandas as pd
        import wandb
        from tqdm import tqdm

        aggregated_metrics = defaultdict(list)
        eval_details = defaultdict(list)

        for i, example in tqdm(enumerate(self.eval_dataset), desc="Evaluating"):
            prompt = example["prompt"]
            ground_truth = example["ground_truth"]

            inputs = [example] * self.val_batch_size
            ground_truths = [ground_truth] * self.val_batch_size
            other_kwargs = {k: [example[k]] * self.val_batch_size for k in example.keys() if k not in ["prompt", "ground_truth"]}

            _, _, completions = self.generate_completions(inputs, only_return_model_output=True)

            for func in self.val_funcs:
                func_name = func.__name__
                binary_array = func(completions, ground_truths, **other_kwargs)

                pass_k = int(any(binary_array))
                avg_k = sum(binary_array) / len(binary_array)
                maj_k = int(sum(binary_array) > (len(binary_array) / 2))

                key_pass = f"{func_name}_pass@{self.val_batch_size}"
                key_avg = f"{func_name}_average@{self.val_batch_size}"
                key_maj = f"{func_name}_maj@{self.val_batch_size}"

                for j, completion in enumerate(completions):
                    eval_details["step"].append(str(self.state.global_step + 1))
                    eval_details["batch_id"].append(f"{i + 1}_{j + 1}")
                    eval_details["prompt"].append(prompt)
                    eval_details["ground_truth"].append(ground_truth)
                    for k, v in other_kwargs.items():
                        eval_details[k].append(v[0])
                    eval_details["completion"].append(completion)
                    eval_details[f"solo_{func_name}"].append(binary_array[j])
                    eval_details[f"batch_{key_pass}"].append(pass_k)
                    eval_details[f"batch_{key_avg}"].append(avg_k)
                    eval_details[f"batch_{key_maj}"].append(maj_k)

                aggregated_metrics[f"val/{key_pass}"].append(pass_k)
                aggregated_metrics[f"val/{key_avg}"].append(avg_k)
                aggregated_metrics[f"val/{key_maj}"].append(maj_k)

        df = pd.DataFrame(dict(eval_details))

        if not hasattr(self, "validation_results"):
            self.validation_results = df
        else:
            self.validation_results = pd.concat([self.validation_results, df])

        if wandb.run is not None and self.accelerator.is_main_process:
            wandb.log({"validation": wandb.Table(dataframe=self.validation_results)})

        for metric_name, values in aggregated_metrics.items():
            if values:
                avg_value = sum(values) / len(values)
            else:
                avg_value = None
            self._metrics[metric_name].append(avg_value)

    def _process_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]):
        prompts = [x["prompt"] for x in inputs]
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
        prompt_inputs = self.processing_class(
            prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
        )
        prompt_inputs = Trainer._prepare_inputs(self, prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        is_truncted = False
        if self.max_prompt_length is not None:
            is_truncted = prompt_ids.size(1) > self.max_prompt_length or prompt_mask.size(1) > self.max_prompt_length
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        return prompts, prompts_text, prompt_inputs, prompt_ids, prompt_mask, is_truncted

    def generate_completions(self, inputs: dict[str, Union[torch.Tensor, Any]], only_return_model_output=False, allow_truncation=True):
        prompts, prompts_text, prompt_inputs, prompt_ids, prompt_mask, is_truncted = self._process_inputs(inputs)

        if not allow_truncation and is_truncted:
            print("Truncation not allowed")
            return None

        # Generate completions using either vLLM or regular generation
        if self.args.use_vllm:
            # First, have main process load weights if needed
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                outputs = self.llm.generate(all_prompts_text, sampling_params=self.sampling_params, use_tqdm=False)
                completion_ids = [out.token_ids for completions in outputs for out in completions.outputs]
            else:
                completion_ids = [None] * len(all_prompts_text)
            # Broadcast the completions from the main process to all processes, ensuring each process receives its
            # corresponding slice.
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts),
                (self.accelerator.process_index + 1) * len(prompts),
            )
            completion_ids = completion_ids[process_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=self.accelerator.device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        else:
            # Regular generation path
            with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                prompt_completion_ids = unwrapped_model.generate(
                    prompt_ids, attention_mask=prompt_mask, generation_config=self.generation_config
                )

            # Compute prompt length and extract completion ids
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]

        num_input_tokens = ((prompt_ids != self.processing_class.pad_token_id) & (prompt_ids != self.processing_class.eos_token_id)).sum().item()
        num_output_tokens = ((completion_ids != self.processing_class.pad_token_id) & (completion_ids != self.processing_class.eos_token_id)).sum().item()
        self.total_input_tokens += num_input_tokens
        self.total_output_tokens += num_output_tokens

        # TODO: change name
        if only_return_model_output:
            prompt_length = prompt_inputs["input_ids"].size(1)
            completion_ids = prompt_completion_ids[:, prompt_length:]
            text_completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
            if is_conversational(inputs[0]):
                text_completions = [[{"role": "assistant", "content": completion}] for completion in text_completions]
            return prompt_inputs["input_ids"], prompt_completion_ids, text_completions # TODO: clean up

        return prompt_completion_ids, completion_ids, prompts, prompts_text, prompt_inputs, prompt_ids, prompt_mask

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The ICPOTrainer does not support returning outputs")

        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)

        # Compute the KL divergence between the model and the reference model
        ref_per_token_logps = inputs["ref_per_token_logps"]
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1

        # Calculate loss
        advantages = inputs["advantages"]
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()

        # Log the metrics
        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)

        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())

        return loss
