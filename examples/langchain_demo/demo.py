"""Local LangChain integration demo: no network, model, or GPU required."""

import json

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from inferenceguard.integrations.langchain import compare_messages


def main():
    chain = RunnableLambda(lambda message: AIMessage(content=message))
    reference = chain.invoke("The cache is warm.")
    matching = chain.invoke("The cache is warm.")
    changed = chain.invoke("The cache is cold.")
    for label, response in (("matching", matching), ("changed", changed)):
        report = compare_messages(reference, response)
        print(json.dumps({"case": label, **report}, indent=2))


if __name__ == "__main__":
    main()
