from unsloth import FastLanguageModel
# from unsloth import FastModel
import datetime
from trl import GRPOConfig, get_peft_config, ModelConfig
import torch
import wandb
import traceback

from trainer.icpo_trainer import ICPOTrainer

def icpo_train(
    config, reward_funcs, val_funcs, train_dataset, eval_dataset
):
    run_config = config["run_config"]
    model_args = config["model_args"]
    lora_args = config["lora_args"]
    training_args_config = config["training_args"]
    
    checkpoint_path = run_config.get("checkpoint_path")
    model_id = run_config["model_id"]
    lora_rank = run_config["lora_rank"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = checkpoint_path if checkpoint_path else model_id,
        max_seq_length = run_config["max_seq_length"],
        max_lora_rank = lora_rank,
        gpu_memory_utilization = run_config["gpu_memory_utilization"],
        **model_args,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r = lora_rank,
        lora_alpha = lora_args.get("lora_alpha", lora_rank),
        random_state = run_config["seed"],
        **lora_args,
    )

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    val_steps = training_args_config.pop("val_steps")
    val_batch_size = training_args_config.pop("val_batch_size")
    logging_dir_base = training_args_config.pop("logging_dir_base")
    correction_bonus = training_args_config.pop("correction_bonus")
    debug = training_args_config.pop("debug")
    training_args = GRPOConfig(
        max_prompt_length=run_config["max_prompt_length"],
        max_completion_length=run_config["max_seq_length"] - run_config["max_prompt_length"],
        run_name=f"{model_id.replace('/', '_')}_{timestamp}",
        logging_dir=f"{logging_dir_base}/run_{timestamp}",
        **training_args_config
    )

    trainer = ICPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        val_steps=val_steps,
        val_batch_size=val_batch_size,
        val_funcs=val_funcs,
        correction_bonus=correction_bonus,
        debug=debug
    )

    # trainer.train(resume_from_checkpoint=checkpoint_path)

    try:
        trainer.train(resume_from_checkpoint=checkpoint_path)
    except Exception as e:
        error_message = str(e)

        # error_traceback = traceback.format_exc()
        # wandb.alert(
        #     title="Script Error",
        #     text=f"An error occurred: {error_message}\n\nTraceback:\n{error_traceback}",
        #     level=wandb.AlertLevel.ERROR,
        # )

        wandb.log({
            "error_type": type(e).__name__,
            "error_message": error_message,
            "error_timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        })

        print(f"Logged error: {error_message}")

    trainer.save_model(training_args.output_dir)
