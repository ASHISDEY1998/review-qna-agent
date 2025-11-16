from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriver

model = OllamaLLM(model="llama2", base_url="http://localhost:11434")
template = """
you are an expert about answering question about a pizza restaurant.
here are some relevant reviews:{reviews}
here is the question to answer:{question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain  = prompt | model

while True:
    print("-----------------------------------------------------------------------")
    print("Welcome to the pizza restaurant chatbot!")
    print("Type 'exit' to quit.")
    question = input("What is your question? ")
    if question == "exit":
        break
    reviews = retriver.invoke(question)
    result = chain.invoke({
        "reviews": reviews,
        "question": question})
    print(result)