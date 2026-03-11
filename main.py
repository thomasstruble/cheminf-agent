import dotenv
dotenv.load_dotenv()

from cix_agent.graph import workflow
from langgraph.checkpoint.memory import MemorySaver

# Compile with memory for local execution
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)
from langchain_core.messages import HumanMessage

import uuid

def main():
    print("Welcome to CIX Agent (Cheminformatics Intelligence Extension).")
    print("Type 'exit' to quit.")
    
    # Generate a thread ID for this session
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    print(f"Session Thread ID: {thread_id}")

    while True:
        user_input = input(f"\n\033[32mUser: \033[0m")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        initial_state = {"messages": [HumanMessage(content=user_input)]}
        
        # Stream the output
        for event in app.stream(initial_state, config=config):
            for key, value in event.items():
                if "messages" in value:
                    print(f"\n[{key}]:")
                    # Print the last message from the node
                    last_msg = value["messages"][-1]
                    if type(last_msg.content) == str:
                        print(last_msg.content)
                    # print(last_msg.content) #prints the whole threadd and id
                    elif 'text' in last_msg.content[0].keys():
                        print(last_msg.content[0]['text'])
                    else:
                        print(last_msg.content)
                    

if __name__ == "__main__":
    main()
