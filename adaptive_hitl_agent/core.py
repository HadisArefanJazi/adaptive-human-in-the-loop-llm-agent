"""Local resources and the four-action routing environment."""
import ast
import json
import math
from collections import namedtuple
from enum import IntEnum as int_enum
from importlib.resources import files

class action_type(int_enum):
    answer_directly = 0
    retrieve = 1
    use_tool = 2
    ask_human = 3

class task_record:
    def __init__(self, task_id, question, acceptable_answers, split, category):
        if not isinstance(acceptable_answers, tuple) or not acceptable_answers:
            raise ValueError("expected a tuple of answers")
        for text in (task_id, question, category, *acceptable_answers):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("task fields must be nonempty strings")
        if split not in ("train", "test"):
            raise ValueError("invalid split")
        self.task_id, self.question = task_id, question
        self.acceptable_answers = acceptable_answers
        self.reference_answer = acceptable_answers[0]
        self.split, self.category = split, category

    @classmethod
    def from_dict(cls, row):
        answers = row.get("acceptable_answers", [row.get("answer")])
        if not isinstance(answers, (list, tuple)):
            raise ValueError("expected a list of answers")
        return cls(row["id"], row["question"], tuple(answers), row["split"], row["category"])

class resource_usage:
    def __init__(self, tokens=0, retrieval_calls=0, tool_calls=0, human_calls=0, latency_units=0.0):
        self.tokens = tokens
        self.retrieval_calls, self.tool_calls = retrieval_calls, tool_calls
        self.human_calls = human_calls
        self.latency_units = latency_units

    def as_dict(self):
        return vars(self).copy()

    def copy(self):
        return resource_usage(**self.as_dict())

    def delta(self, earlier):
        changes = {key: value - vars(earlier)[key] for key, value in vars(self).items()}
        return resource_usage(**changes)

model_answer = namedtuple("model_answer", "text confidence")
document_record = namedtuple("document_record", "doc_id title text answer")
retrieved_document = namedtuple("retrieved_document", "document score")
step_result = namedtuple("step_result", "observation reward done answer correct action")
feature_names = ("direct_confidence", "math_signal", "ambiguity_signal", "query_length",
                 "has_retrieval", "has_tool_output", "step_progress")

observation_fields = ("features feature_names direct_confidence math_signal ambiguity_signal "
                      "has_retrieval has_tool_output step_index")

class observation_record(namedtuple("observation", observation_fields)):
    def as_dict(self):
        return dict(zip(self.feature_names, self.features))

def normalize_answer(text):
    text = text.casefold().replace("°", "")
    cleaned = "".join(c if c.isalnum() or c in "_#.-" else " " for c in text)
    return " ".join(cleaned.split()).rstrip(".")

def is_correct(answer, acceptable_answers):
    answer = normalize_answer(answer)
    return bool(answer) and any(answer == normalize_answer(a) for a in acceptable_answers)

stopwords = set("a an and are at for in is of on the to what when where which who".split())

def tokenize(text):
    cleaned = "".join(c if c.isascii() and (c.isalnum() or c == "#") else " " for c in text.casefold())
    return [word for word in cleaned.split() if word not in stopwords]

class bm25_retriever:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = list(documents)
        if not self.documents or not 0 < k1 < math.inf or not 0 <= b <= 1:
            raise ValueError("invalid BM25 configuration")
        self.k1, self.b = k1, b
        self.words = [tokenize(doc.title + " " + doc.text) for doc in self.documents]
        count = len(self.documents)
        self.average_length = sum(map(len, self.words)) / count
        frequencies = {}
        for words in self.words:
            for word in set(words):
                frequencies[word] = frequencies.get(word, 0) + 1
        self.idf = {word: math.log(1 + (count - n + 0.5) / (n + 0.5))
                    for word, n in frequencies.items()}

    @classmethod
    def from_package_data(cls):
        path = files("adaptive_hitl_agent.data").joinpath("knowledge_base.json")
        return cls(document_record(**row) for row in json.loads(path.read_text(encoding="utf-8")))

    def _score(self, query, words):
        score = 0.0
        for word in query:
            frequency = words.count(word)
            if frequency:
                length_factor = 1 - self.b + self.b * len(words) / self.average_length
                denominator = frequency + self.k1 * length_factor
                score += self.idf[word] * frequency * (self.k1 + 1) / denominator
        return score

    def retrieve(self, query, top_k=2):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        terms = tokenize(query)
        ranked = [retrieved_document(doc, self._score(terms, words))
                  for doc, words in zip(self.documents, self.words)]
        ranked.sort(key=lambda item: (-item.score, item.document.doc_id))
        return ranked[:top_k]

class calculator_error(ValueError):
    pass

class safe_calculator:
    operations = {
        ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
        ast.Pow: lambda a, b: a ** b,
    }

    def extract_expression(self, question):
        if len(question) > 1024:
            raise calculator_error("input too long")
        text = question.strip()
        lower = text.replace("İ", "i").replace("ı", "i").replace("ſ", "s").lower()
        for prefix in ("calculate", "compute", "what is"):
            if lower.startswith(prefix):
                rest = text[len(prefix):]
                if rest and not rest[0].isalnum() and rest[0] != "_":
                    text = rest.lstrip()
                break
        text = text.rstrip("?").strip().rstrip(".").strip()
        if not any(c.isdecimal() for c in text) or not any(c in "+-*/%" for c in text):
            raise calculator_error("expected arithmetic")
        if any(not (c.isdecimal() or c.isspace() or c in "()+-*/%.") for c in text):
            raise calculator_error("unsupported character")
        return text

    def _checked(self, value):
        if type(value) not in (int, float) or not abs(value) <= 1e12:
            raise calculator_error("expected a bounded real number")
        return value

    def _evaluate(self, node, depth=0):
        if depth > 32:
            raise calculator_error("too deeply nested")
        if isinstance(node, ast.Constant):
            return self._checked(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._evaluate(node.operand, depth + 1)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in self.operations:
            left = self._evaluate(node.left, depth + 1)
            right = self._evaluate(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise calculator_error("exponent too large")
            return self._checked(self.operations[type(node.op)](left, right))
        raise calculator_error("unsupported operation")

    def calculate(self, question):
        expression = self.extract_expression(question)
        try:
            tree = ast.parse(expression, mode="eval")
            if len(list(ast.walk(tree))) > 128:
                raise calculator_error("too many operations")
            value = self._evaluate(tree.body)
        except (SyntaxError, ArithmeticError, RecursionError, ValueError) as error:
            raise calculator_error(str(error)) from error
        return str(int(value)) if value == int(value) else str(value)

class rule_based_language_model:
    _memory = {
        "what is the capital of france?": "paris",
        "who wrote hamlet?": "william shakespeare",
        "at what temperature does water freeze in celsius?": "0°C",
        "what is the largest planet in our solar system?": "jupiter",
        "which planet is known as the red planet?": "mars",
        "what is the capital of japan?": "tokyo",
        "what is the chemical symbol for gold?": "Au",
        "at what temperature does water boil in celsius?": "100°C",
    }

    def answer(self, question, documents=(), tool_output=None):
        if tool_output and tool_output.casefold() != "tool_error":
            return model_answer(tool_output, 0.99)
        if documents and documents[0].score > 0:
            best = documents[0]
            return model_answer(best.document.answer, min(0.98, 0.72 + best.score / 20))
        key = question.casefold().strip()
        if key in self._memory:
            return model_answer(self._memory[key], 0.96)
        return model_answer("i don't know", 0.08)

    def confidence(self, question, documents=(), tool_output=None):
        return self.answer(question, documents, tool_output).confidence

class oracle_human_reviewer:
    def answer(self, task):
        return task.reference_answer

class reward_config_type:
    def __init__(self, success_reward=1.0, failure_penalty=-0.25, token_cost=0.002,
                 retrieval_cost=0.08, tool_cost=0.04, human_cost=0.45, latency_cost=0.02):
        self.success_reward, self.failure_penalty = success_reward, failure_penalty
        self.token_cost, self.latency_cost = token_cost, latency_cost
        self.retrieval_cost, self.tool_cost = retrieval_cost, tool_cost
        self.human_cost = human_cost
        for name, value in self.as_dict().items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name.endswith("_cost") and value < 0:
                raise ValueError(f"{name} cannot be negative")

    def as_dict(self):
        return vars(self).copy()

class assistance_environment:
    _ambiguity_terms = (
        "ambiguous", "approve", "choose for me", "missing", "no criteria",
        "no preference", "personal judgment", "sensitive", "should i", "which one should",
    )

    def __init__(self, task, retriever, language_model, calculator, human_reviewer,
                 reward_config=None, max_steps=3, retrieval_top_k=2):
        if min(max_steps, retrieval_top_k) < 1:
            raise ValueError("step and retrieval limits must be positive")
        self.task, self.retriever = task, retriever
        self.language_model = language_model
        self.calculator, self.human_reviewer = calculator, human_reviewer
        self.reward_config = reward_config or reward_config_type()
        self.max_steps, self.retrieval_top_k = max_steps, retrieval_top_k
        self.documents = []
        self.tool_output = self.answer = None
        self.usage = resource_usage()
        self.steps = 0
        self.done = False

    def observe(self):
        question = self.task.question
        confidence = self.language_model.confidence(question, self.documents, self.tool_output)
        text = "".join(question.casefold().split())
        subtraction = any(a.isdecimal() and b == "-" and c.isdecimal()
                          for a, b, c in zip(text, text[1:], text[2:]))
        arithmetic = any(c.isdecimal() for c in text) and any(c in "+*/%" for c in text)
        math_signal = float(arithmetic or subtraction)
        ambiguity = float(any(term in question.casefold() for term in self._ambiguity_terms))
        retrieved, used_tool = bool(self.documents), self.tool_output is not None
        features = (confidence, math_signal, ambiguity, min(1.0, len(question.split()) / 20),
                    float(retrieved), float(used_tool), self.steps / self.max_steps)
        return observation_record(features, feature_names, confidence, math_signal, ambiguity,
                                  retrieved, used_tool, self.steps)

    def available_actions(self):
        if self.done:
            return ()
        actions = [action_type.answer_directly]
        if self.steps < self.max_steps - 1:
            if not self.usage.retrieval_calls:
                actions.append(action_type.retrieve)
            if not self.usage.tool_calls:
                actions.append(action_type.use_tool)
        actions.append(action_type.ask_human)
        return tuple(actions)

    def step(self, action):
        if self.done:
            raise RuntimeError("episode already finished")
        action = action_type(action)
        if action not in self.available_actions():
            raise ValueError("unavailable action")
        question = self.task.question
        usage = self.usage
        before = usage.copy()
        self.steps += 1
        if action == action_type.retrieve:
            self.documents = self.retriever.retrieve(question, top_k=self.retrieval_top_k)
            usage.tokens += sum(len(item.document.text.split()) for item in self.documents)
            usage.retrieval_calls += 1
            usage.latency_units += 1.0
        elif action == action_type.use_tool:
            try:
                self.tool_output = self.calculator.calculate(question)
            except calculator_error:
                self.tool_output = "tool_error"
            usage.tokens += 4
            usage.tool_calls += 1
            usage.latency_units += 0.5
        elif action == action_type.ask_human:
            self.answer = self.human_reviewer.answer(self.task)
            usage.tokens += 5
            usage.human_calls += 1
            usage.latency_units += 5.0
            self.done = True
        else:
            self.answer = self.language_model.answer(question, self.documents, self.tool_output).text
            usage.tokens += len(question.split()) + max(1, len(self.answer.split())) + 2
            usage.latency_units += 0.5
            self.done = True

        reward = -self._resource_penalty(usage.delta(before))
        correct = None
        if self.done:
            correct = is_correct(self.answer, self.task.acceptable_answers)
            reward += self.reward_config.success_reward if correct else self.reward_config.failure_penalty
        observation = None if self.done else self.observe()
        return step_result(observation, reward, self.done, self.answer, correct, action)

    def _resource_penalty(self, usage):
        cost = self.reward_config
        return (cost.token_cost * usage.tokens + cost.retrieval_cost * usage.retrieval_calls
                + cost.tool_cost * usage.tool_calls + cost.human_cost * usage.human_calls
                + cost.latency_cost * usage.latency_units)

    @property
    def total_resource_penalty(self):
        return self._resource_penalty(self.usage)
