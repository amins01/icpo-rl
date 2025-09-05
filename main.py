import yaml
from dotenv import load_dotenv

from train import icpo_train
from utils.datasets import load_countdown_3_4_dataset, load_aime_dataset, load_gsm8k_dataset
from utils.reward_functions import answer_correctness_reward, iterative_answer_correctness_reward, reasoning_format_reward

REWARD_FUNCTIONS_MAP = {
    "answer_correctness_reward": answer_correctness_reward,
    "iterative_answer_correctness_reward": iterative_answer_correctness_reward,
    "reasoning_format_reward": reasoning_format_reward,
}

def load_dataset(dataset_name, model_id, **kwargs):
    if dataset_name == "countdown_3_4":
        return load_countdown_3_4_dataset(model_id, **kwargs)
    
    if dataset_name == "aime":
        return load_aime_dataset(model_id, **kwargs)
    
    if dataset_name == "gsm8k":
        return load_gsm8k_dataset(model_id, **kwargs)
    
    raise ValueError("Invalid dataset name", dataset_name)

def main():
    load_dotenv()

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    run_config = config["run_config"]
    seed = run_config["seed"]
    model_id = run_config["model_id"]
    dataset_name = run_config["dataset_name"]
    val_size = run_config["val_size"]
    test_size = run_config["test_size"]
    correction_incentive = run_config["correction_incentive"]
    correction_steps = run_config["correction_steps"]

    dataset = load_dataset(
        dataset_name=dataset_name,
        model_id=model_id,
        correction_incentive=correction_incentive,
        correction_steps=correction_steps
    )
    
    train_test_split = dataset.train_test_split(test_size=test_size, seed=seed)
    train_dataset = train_test_split["train"]
    test_dataset = train_test_split["test"]

    train_val_split = train_dataset.train_test_split(test_size=val_size, seed=seed)
    train_dataset = train_val_split["train"]
    val_dataset = train_val_split["test"]

    print("Sample from train:")
    for item in train_dataset.take(2):
        print(item)
    
    print("Train Dataset:", train_dataset)
    print("Val Dataset:", val_dataset)
    print("Test Dataset:", test_dataset)

    try:
        reward_funcs = [REWARD_FUNCTIONS_MAP[name] for name in run_config["reward_function_names"]]
        val_funcs = [REWARD_FUNCTIONS_MAP[name] for name in run_config["validation_function_names"]]
    except KeyError as e:
        print(f"Invalid reward function: {e.args[0]}")
        return

    # TODO: add TrlParser
    # TODO: add custom logger callback
    
    icpo_train(
        config=config,
        reward_funcs=reward_funcs,
        val_funcs=val_funcs,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

if __name__ == "__main__":
    main()
