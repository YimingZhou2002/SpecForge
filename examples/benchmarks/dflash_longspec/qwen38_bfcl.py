"""BFCL-v3 local multi-turn execution with the Qwen tool-call format."""

import ast
from copy import deepcopy
from importlib import import_module
import inspect
import json
import random
import re
from time import perf_counter


CATEGORY = "BFCL_v3_multi_turn_long_context"
TOOL = re.compile(r"<tool_call>\s*<function=([\w.]+)>\s*(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([\w]+)>\s*(.*?)\s*</parameter>", re.S)
SCHEMA_TYPES = {"dict": "object", "tuple": "array", "list": "array", "float": "number", "int": "integer"}


def convert_schema(value):
    if isinstance(value, list):
        return [convert_schema(item) for item in value]
    if isinstance(value, dict):
        return {
            k: SCHEMA_TYPES.get(v, v) if k == "type" and isinstance(v, str) else convert_schema(v)
            for k, v in value.items()
        }
    return value


def tools_for(case):
    return [
        {"type": "function", "function": {
            "name": item["name"], "description": item["description"],
            "parameters": convert_schema(item["parameters"]),
        }}
        for item in case["function"]
    ]


def parse_calls(text, tools):
    schemas = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    calls = []
    for name, raw in TOOL.findall(text):
        arguments = {}
        for key, value in PARAM.findall(raw):
            kind = schemas.get(name, {}).get(key, {}).get("type")
            if kind not in (None, "string"):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            arguments[key] = value
        calls.append({"name": name, "arguments": arguments})
    return calls


class Environment:
    """The official simulated classes with a literal/allowlisted dispatcher."""

    def __init__(self, case):
        from bfcl.eval_checker.multi_turn_eval.multi_turn_utils import (
            CLASS_FILE_PATH_MAPPING, STATELESS_CLASSES,
        )

        self.instances = {}
        self.methods = {}
        self.random = random.Random(case["id"])
        for name in case["involved_classes"]:
            instance = getattr(import_module(CLASS_FILE_PATH_MAPPING[name]), name)()
            if name not in STATELESS_CLASSES:
                self.run_seeded(instance._load_scenario,
                                deepcopy(case["initial_config"].get(name, {})), long_context=True)
            self.instances[name] = instance
            self.methods.update(
                (key, method) for key, method in inspect.getmembers(instance, inspect.ismethod)
                if not key.startswith("_") and key != "xargs"
            )

    def state(self):
        return deepcopy({
            name: {key: value for key, value in vars(instance).items() if not key.startswith("_")}
            for name, instance in self.instances.items()
        })

    def call(self, name, arguments, positional=()):
        try:
            return self.run_seeded(self.methods[name], *positional, **arguments)
        except Exception as exc:
            return f"Error during execution: {exc}"

    def run_seeded(self, method, *args, **kwargs):
        state = random.getstate()
        random.setstate(self.random.getstate())
        try:
            return method(*args, **kwargs)
        finally:
            self.random.setstate(random.getstate())
            random.setstate(state)

    def reference_call(self, node):
        if not isinstance(node.func, ast.Name) or node.func.id not in self.methods:
            raise ValueError("Invalid BFCL reference function")
        if any(arg.arg is None for arg in node.keywords):
            raise ValueError("Unpacking is unsupported in BFCL references")
        positional = [self.reference_value(v) for v in node.args]
        arguments = {v.arg: self.reference_value(v.value) for v in node.keywords}
        result = self.call(node.func.id, arguments, positional)
        names = inspect.signature(self.methods[node.func.id]).parameters
        rendered = dict(zip(names, positional), **arguments)
        return {"name": node.func.id, "arguments": rendered}, result

    def reference_value(self, node):
        return self.reference_call(node)[1] if isinstance(node, ast.Call) else ast.literal_eval(node)


def tool_message(output):
    if isinstance(output, dict):
        try:
            output = json.dumps(output)
        except TypeError:
            pass
    return {"role": "tool", "content": str(output)}


def reference_profile(case, answers, tokenize):
    environment = Environment(case)
    tools, messages, maximum = tools_for(case), [], 0
    for turn, expected in zip(case["question"], answers, strict=True):
        messages.extend(turn)
        maximum = max(maximum, len(tokenize(messages, tools)))
        for call in expected:
            function, output = environment.reference_call(ast.parse(call, mode="eval").body)
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"function": function}]})
            messages.append(tool_message(output))
            maximum = max(maximum, len(tokenize(messages, tools)))
        messages.append({"role": "assistant", "content": "Done."})
    return maximum


def session(case, answers, generate, tokenize, *, context_cap, steps=21):
    tools, messages, records = tools_for(case), [], []
    available = {t["function"]["name"] for t in tools}
    environment, reference = Environment(case), Environment(case)
    tool_seconds, state_passes, finished = 0.0, [], True
    for turn_index, (turn, expected) in enumerate(zip(case["question"], answers, strict=True)):
        messages.extend(turn)
        called = False
        for step in range(steps):
            ids = tokenize(messages, tools)
            if len(ids) > context_cap:
                finished = False
                break
            row = generate(ids, limit=512)
            row.update(turn=turn_index, step=step)
            records.append(row)
            calls = parse_calls(row["prediction"], tools)
            if not calls:
                messages.append({"role": "assistant", "content": row["prediction"]})
                break
            if step + 1 >= steps:
                finished = False
                break
            called = True
            content = row["prediction"].split("<tool_call>", 1)[0].strip()
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"type": "function", "function": call} for call in calls
            ]})
            started = perf_counter()
            for call in calls:
                name = call["name"]
                output = environment.call(name, call["arguments"]) if name in available else "Unknown tool"
                messages.append(tool_message(output))
            tool_seconds += perf_counter() - started
        if not finished:
            break
        for call in expected:
            reference.reference_call(ast.parse(call, mode="eval").body)
        state_passes.append(bool(not expected or (called and environment.state() == reference.state())))
    return {
        "id": case["id"], "score": float(finished and all(state_passes)),
        "completed": finished, "state_passes": state_passes,
        "tool_seconds": tool_seconds, "calls": records,
    }
