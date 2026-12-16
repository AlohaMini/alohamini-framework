"""Fast-RUA's single Python tool call per decision, or a local demonstration."""

from alohamini.agents.gateway import GatewayAgent
from alohamini.agents.runtime import Decision


def prompt(tools):
    return (
        "Operate the AlohaMini using the python tool. Use one short Python cell at a time. "
        "The session preserves variables, robot, np and math. Check feedback before continuing. "
        "Use finish to end an incomplete episode.\n" + tools.describe()
    )


class Program:
    """A local teacher program. Cell separators define the decision boundaries."""

    stop_on_error = True

    def __init__(self, path=None, *, cells=None):
        if path is not None:
            from rua_harness.runtime.script import cells_of

            cells = cells_of(path.read_text(encoding="utf-8"))
        if not cells or any(not isinstance(cell, str) or not cell.strip() for cell in cells):
            raise ValueError("Empty demonstration")
        self.cells = iter(cells)

    prompt = staticmethod(prompt)

    def decide(self, session):
        code = next(self.cells, None)
        return Decision(code) if code else None


class FastRua(GatewayAgent):
    prompt = staticmethod(prompt)

    def __init__(self, api_base, model):
        from rua_harness.runtime.episode import TOOLS

        self.tools = TOOLS
        super().__init__(api_base, model)

    def decide(self, session):
        text, name, args = self.ask(session)
        if name is None:
            return Decision(text=text)
        if name == "finish":
            if args.get("status") not in ("stuck", "no_budget", "keep_partial"):
                raise ValueError("Unexpected Fast-RUA finish status")
            return Decision(text=args.get("summary", ""), finish=True, status=args["status"])
        if name != "python" or not isinstance(args.get("code"), str):
            raise ValueError("Expected python(code) or finish")
        return Decision(args["code"], text)
