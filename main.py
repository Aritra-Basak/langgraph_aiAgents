from dotenv import load_dotenv
from typing_extensions import TypedDict
from typing import Annotated
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
import yfinance as yf
import requests

# load environment variables from a .env file
load_dotenv()

from langgraph.checkpoint.memory import MemorySaver

# for storing the previous conversation, using the langgraph's own MemorySaver()
memory = MemorySaver()

class State(TypedDict):
    messages: Annotated[list, add_messages]

# While using the @tools we need to mention a doc-String to define the purpose of the function so that tools from langGraph can understand it's purpose.
@tool
def get_stock_price(company_name: str) -> float:
    """
    Fetches the current live price of a stock using yfinance.
    Note: This method uses the yfinance library.
    """
    try:
        # Get the ticker object
        ticker_obj = yf.Ticker(company_name)

        # Get the stock info
        info = ticker_obj.info

        # Extract the ticker symbol
        ticker_symbol = info.get('symbol')

        if not ticker_symbol:
            raise ValueError(f"Could not find ticker symbol for {company_name}")

        # Get the data for the ticker
        data = yf.Ticker(ticker_symbol).history(period="1d", interval="1m")

        if data.empty:
            raise ValueError(f"No price data found for ticker '{ticker_symbol}'")
        latest_price = data["Close"].iloc[-1]
        return round(latest_price, 2)
    except Exception as e:
        print(f"Error fetching stock price: {e}")
        return None


# Here we can pass all the tools function that needs to be used.

tools = [get_stock_price]

llm = init_chat_model("google_genai:gemini-2.0-flash")
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


builder = StateGraph(State)
builder.add_node('assistant', chatbot)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, 'assistant')
builder.add_conditional_edges('assistant', tools_condition)
builder.add_edge("tools", 'assistant')

# Compiling the graph with the builder including the memory.
graph = builder.compile(checkpointer=memory)

config1 = {"configurable": {"thread_id": 1}}
msg = "I want to by 20 Amazon Stocks using current price. What will be the total cost?"
state = graph.invoke({"messages": [{"role": "user", "content": msg}]}, config=config1)
print(state["messages"][-1].content)

msg2 = "what is the current price of Apple?"
state = graph.invoke({"messages": [{"role": "user", "content": msg2}]}, config=config1)
print(state["messages"][-1].content)