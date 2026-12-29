"""What coding clients send: a long system prompt, 15 to 60 tools with nested schemas, arguments full of quotes and code."""

CODE = 'def path(p: str) -> str:\n\t"""Join \'a\' and "b"."""\n    return f"C:\\\\Users\\\\{p}\\n" if p else None  # 100% <b>&amp;</b>\n\nprint(path("x"))\n'
FILE = "C:\\Users\\core\\My Project\\src\\new file.py"
TODOS = [{"content": "Read \"config.json\"", "status": "in_progress", "activeForm": "Reading"},
         {"content": "Fix C:\\tmp\\a.ts, line 3", "status": "pending", "activeForm": "Fixing", "tags": ["a", "b"]}]


def obj(required: list, **properties) -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": properties, "required": required, "additionalProperties": False}


def string(about: str, **more) -> dict:
    return {"type": "string", "description": about, **more}


TODO = obj(["content", "status", "activeForm"], content=string("The step", minLength=1), status=string("State", enum=["pending", "in_progress", "completed"]),
           activeForm=string("Shown while it runs", minLength=1), tags={"type": "array", "items": {"type": "string"}})
BASE = [
    ("Bash", "Runs a command.\n\nUsage:\n- Quote paths with spaces, e.g. cd \"/a b\"", obj(["command"], command=string("The command"), timeout={"type": "number", "description": "ms"}, run_in_background={"type": "boolean"})),
    ("Read", "Reads a file.", obj(["file_path"], file_path=string("Absolute path"), offset={"type": "integer", "minimum": 0}, limit={"type": "integer", "exclusiveMinimum": 0})),
    ("Write", "Writes a file, overwriting it.", obj(["file_path", "content"], file_path=string("Absolute path"), content=string("The whole content"))),
    ("Edit", "Replaces text in a file.", obj(["file_path", "old_string", "new_string"], file_path=string("Absolute path"), old_string=string("Old"), new_string=string("New"), replace_all={"type": "boolean", "default": False})),
    ("TodoWrite", "Keeps the list of steps.", obj(["todos"], todos={"type": "array", "description": "The whole list", "items": TODO})),
    ("ListMcpResources", "Lists resources. Takes nothing.", {"type": "object", "properties": {}}),
    ("Grep", "Searches files.", obj(["pattern"], pattern=string("A regular expression"), output_mode=string("Form", enum=["content", "files_with_matches", "count"]), **{"-i": {"type": "boolean"}, "-A": {"type": "number"}})),
    ("SetValue", "Sets one value.", obj(["key", "value"], key=string("Name"), value={"anyOf": [{"type": "string"}, {"type": "null"}]}, level={"enum": ["1", "2"]})),
]


def tools(count: int) -> list:
    """(name, description, schema) of `count` tools; past the first ones they look like those of MCP servers."""
    filler = obj(["query"], query=string("What to look for"), filters={"type": "object", "properties": {"kinds": {"type": "array", "items": {"type": "string", "enum": ["issue", "page"]}},
                 "range": {"type": "object", "properties": {"from": {"type": "integer"}, "to": {"type": ["integer", "null"]}}}}}, limit={"type": "integer", "default": 10, "maximum": 100})
    return (BASE + [(f"mcp__server_{i // 8}__search_{i}", f"Searches source {i}. Use it when the user names source {i}.", filler) for i in range(count)])[:count]


def openai_tools(count: int = 15) -> list:
    return [{"type": "function", "function": {"name": n, "description": d, "parameters": s}} for n, d, s in tools(count)]


def anthropic_tools(count: int = 15) -> list:
    return [{"name": n, "description": d, "input_schema": s} for n, d, s in tools(count)]


SYSTEM = "You are a coding agent. Use the tools to do what the user asks. When the user gives a tool call with its arguments, make exactly that call.\n" + "".join(
    f"\n# Rule {i}\n- Keep answers short (rule {i}). Never guess \"paths\" or <tags>; code is `inline`.\n" for i in range(60))


def ask_call(mark: str, name: str, args: dict) -> str:
    import json
    return f"[[{mark}]] Call the tool {name} once, with exactly these arguments (given as JSON), and nothing else:\n{json.dumps(args, ensure_ascii=False)}"
