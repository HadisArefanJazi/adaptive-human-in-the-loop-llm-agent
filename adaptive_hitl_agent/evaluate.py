"""Baseline policies, evaluation metrics, and reproducible experiments."""

import json
from importlib.resources import files
from pathlib import Path as path_type
from collections import namedtuple
from .core import (action_type, assistance_environment, reward_config_type, bm25_retriever,
                   normalize_answer, resource_usage, oracle_human_reviewer,
                   rule_based_language_model, safe_calculator, task_record)
from .dqn import training_config, train_dqn

class direct_only_policy:
    def select_action(self, observation, available_actions):
        return action_type.answer_directly

class confidence_gated_rag_policy:
    def __init__(self, confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold

    def select_action(self, observation, available_actions):
        if observation.direct_confidence < self.confidence_threshold and action_type.retrieve in available_actions:
            return action_type.retrieve
        return action_type.answer_directly

class always_retrieve_policy:
    def select_action(self, observation, available_actions):
        return action_type.retrieve if action_type.retrieve in available_actions else action_type.answer_directly

class heuristic_routing_policy(confidence_gated_rag_policy):
    def select_action(self, observation, available_actions):
        if observation.ambiguity_signal >= 0.5 and action_type.ask_human in available_actions:
            return action_type.ask_human
        if (observation.math_signal >= 0.5 and not observation.has_tool_output
                and action_type.use_tool in available_actions):
            return action_type.use_tool
        return super().select_action(observation, available_actions)

class no_human_policy:
    def __init__(self, learned_policy):
        self.learned_policy = learned_policy

    def select_action(self, observation, available_actions):
        allowed = [a for a in available_actions if a is not action_type.ask_human]
        return self.learned_policy.select_action(observation, allowed)

abstention_answers = {"", normalize_answer("i don't know"), "tool_error", "none"}

def is_autonomous_answer(answer, human_intervention):
    return not human_intervention and answer is not None and normalize_answer(answer) not in abstention_answers

metric_fields = ("system_success autonomous_success autonomous_answer_precision "
                 "autonomous_answer_coverage average_reward average_tokens average_retrieval_calls "
                 "average_tool_calls average_latency intervention_frequency average_steps success_by_category")

class policy_metrics(namedtuple("metrics", metric_fields)):
    def as_dict(self):
        return {**self._asdict(), "success_by_category": self.success_by_category.copy()}

def evaluate_policy(policy, tasks, environment_factory):
    if not tasks:
        raise ValueError("evaluation requires at least one task")

    totals = {**resource_usage().as_dict(), "reward": 0.0, "steps": 0}
    correct_count = autonomous_correct = answered = answered_correct = 0
    categories = {}

    for task in tasks:
        environment = environment_factory(task)
        observation = environment.observe()
        total_reward = 0.0
        while not environment.done:
            action = policy.select_action(observation, environment.available_actions())
            result = environment.step(action)
            total_reward += result.reward
            observation = result.observation

        correct = bool(result.correct)
        human = environment.usage.human_calls > 0
        correct_count += correct
        autonomous_correct += correct and not human
        if is_autonomous_answer(environment.answer, human):
            answered += 1
            answered_correct += correct

        category = categories.setdefault(task.category, [0, 0])
        category[0] += correct
        category[1] += 1
        for key, value in environment.usage.as_dict().items():
            totals[key] += value
        totals["reward"] += total_reward
        totals["steps"] += environment.steps

    count = len(tasks)
    return policy_metrics(
        system_success=correct_count / count,
        autonomous_success=autonomous_correct / count,
        autonomous_answer_precision=answered_correct / answered if answered else 0.0,
        autonomous_answer_coverage=answered / count,
        average_reward=totals["reward"] / count,
        average_tokens=totals["tokens"] / count,
        average_retrieval_calls=totals["retrieval_calls"] / count,
        average_tool_calls=totals["tool_calls"] / count,
        average_latency=totals["latency_units"] / count,
        intervention_frequency=totals["human_calls"] / count,
        average_steps=totals["steps"] / count,
        success_by_category={name: correct / total for name, (correct, total) in categories.items()},
    )

def format_metrics(metrics):
    rows = ["policy              system autonomous precision coverage reward retrievals tools human"]
    for name, m in metrics.items():
        rows.append(f"{name:19} {m.system_success:6.1%} {m.autonomous_success:10.1%} "
                    f"{m.autonomous_answer_precision:9.1%} {m.autonomous_answer_coverage:8.1%} "
                    f"{m.average_reward:6.3f} {m.average_retrieval_calls:10.2f} "
                    f"{m.average_tool_calls:5.2f} {m.intervention_frequency:5.1%}")
    return "\n".join(rows)

class experiment_config:
    def __init__(self, training_episodes=3000, seed=7, max_steps=3, retrieval_top_k=2, reward=None):
        if min(training_episodes, max_steps, retrieval_top_k) < 1:
            raise ValueError("episodes and limits must be positive")
        self.training_episodes, self.seed = training_episodes, seed
        self.max_steps, self.retrieval_top_k = max_steps, retrieval_top_k
        self.reward = reward or reward_config_type()

    def as_dict(self):
        return {**vars(self), 'reward': self.reward.as_dict()}

agent_components = namedtuple("agent_components", "retriever language_model calculator human_reviewer")

def load_tasks():
    path = files("adaptive_hitl_agent.data").joinpath("tasks.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    tasks = [task_record.from_dict(json.loads(line)) for line in lines if line.strip()]
    if len({task.task_id for task in tasks}) != len(tasks):
        raise ValueError("task_record ids must be unique")
    questions = [task.question.casefold().strip() for task in tasks]
    if len(set(questions)) != len(questions):
        raise ValueError("benchmark questions must be unique across splits")
    return tasks

def make_environment_factory(components, config):
    def factory(task):
        return assistance_environment(task, *components, reward_config=config.reward,
                                      max_steps=config.max_steps, retrieval_top_k=config.retrieval_top_k)
    return factory

def run_experiment(config=None, output_dir=None):
    config = config or experiment_config()
    tasks = load_tasks()
    train_tasks = [task for task in tasks if task.split == "train"]
    test_tasks = [task for task in tasks if task.split == "test"]
    if not train_tasks or not test_tasks:
        raise ValueError("benchmark data must contain non-empty train and test splits")

    components = agent_components(bm25_retriever.from_package_data(), rule_based_language_model(),
                                  safe_calculator(), oracle_human_reviewer())
    factory = make_environment_factory(components, config)
    learning = training_config(episodes=config.training_episodes, seed=config.seed)
    learned_policy = train_dqn(train_tasks, factory, learning)

    policies = {
        "adaptive_rl": learned_policy,
        "confidence_rag": confidence_gated_rag_policy(),
        "always_retrieve": always_retrieve_policy(),
        "heuristic_router": heuristic_routing_policy(),
        "no_human": no_human_policy(learned_policy),
        "direct_only": direct_only_policy(),
    }
    metrics = {name: evaluate_policy(policy, test_tasks, factory) for name, policy in policies.items()}
    if output_dir is not None:
        output_dir = path_type(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "config": config.as_dict(),
            "training": learning.as_dict(),
            "metrics": {name: scores.as_dict() for name, scores in metrics.items()},
        }
        text = json.dumps(payload, indent=2) + "\n"
        (output_dir / "metrics.json").write_text(text, encoding="utf-8")
    return metrics
