from chains import build_rag_chain

chain = build_rag_chain()

while True:
    q = input("\n🧑 Ask a medical question (or 'exit'): ")
    if q.lower() == "exit":
        break

    answer = chain.invoke(q)
    print("\n🧠 Answer:\n")
    print(answer)
