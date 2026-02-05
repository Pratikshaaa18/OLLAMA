from langchain_community.llms import Ollamallm

llm = Ollamallm(model="tinyllama")

while True:
    prompt = input("You: ")
    if prompt.lower() == "exit":
        break

    response = llm(prompt)
    print("LLM:", response)