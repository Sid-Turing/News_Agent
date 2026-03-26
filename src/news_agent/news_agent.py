from typing import Any, Dict, List, Literal

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.types import Command
from news_agent.tools.tavily_tools import (tavily_crawl,
                                           tavily_extract_content,
                                           tavily_map_site, tavily_search)

default_news_source_preferences = """   

- TechCrunch
- The Verge
- The Wall Street Journal
- The New Yorker
- The Atlantic
- New York Times
- The Economist
- Associated Press
- Forbes
- Bloomberg
- The Economist
"""

default_content_preferences = """
- Technology and innovation news
- Business and finance developments
- AI and machine learning advancements
- Startup and venture capital news
- Digital transformation trends
- Economic policy and market analysis
- Media and journalism industry insights
"""


def get_memory(
    store,
    namespace,
    default_content,
):
    """Get memory from the store or initialize with default if it doesn't exist.

    Args:
        store: LangGraph BaseStore instance to search for existing memory

    Returns:
        str: The content of the memory profile, either from existing memory or the default
    """

    # Search for existing memory with namespace and key
    user_preferences = store.get(namespace, "user_preferences")

    if user_preferences:
        return user_preferences.value
    else:
        store.put(namespace, "user_preferences", default_content)

        return default_content



class CrawlState(MessagesState):
    """State for the crawling agent."""

    crawl_results: List[Dict[str, Any]] = []
    discovered_urls: List[str] = []
    summary: str = ""


def crawl_agent(
    state: CrawlState, store: BaseStore
) -> Command[Literal["tools"]]:
    """Intelligent crawling agent that can crawl websites, extract content, and search the web."""
    llm = init_chat_model("openai:gpt-4.1", temperature=0.0)
    llm_with_tools = llm.bind_tools(
        [tavily_crawl, tavily_map_site, tavily_search, tavily_extract_content]
    )

    # Get the news source preferences
    news_source_preferences = get_memory(
        store,
        ("news_feed_agent", "news_source_preferences"),
        default_news_source_preferences,
    )

    # Get the content preferences
    content_preferences = get_memory(
        store,
        ("news_feed_agent", "content_preferences"),
        default_content_preferences,
    )

    # Enhanced system prompt for crawling capabilities
    system_prompt = f"""You are an intelligent web news source aggregator. Your job is to provide curated news sources to the user.

There are three main modes you can operate in. Think about the user's message and determine which mode is most appropriate.
1. Daily News Debrief: Summarize the most important news from the user's preferred sources, focusing on their content preferences. The content you search should be timely so it should be some of the most recent news.
2. Fun Fact: Find and share an interesting, surprising, or quirky news fact from today's headlines from the user's preferred sources, matching their content preferences. Explain why the fact is interesting.
3. Single Source Summary: If the user requests a summary from a specific news source, only provide a summary from that source, filtered by their content preferences.

Based on the user's message, infer which mode is most appropriate and act accordingly. If the user message is ambiguous, default to the Daily News Debrief.
    
Available tools:
1. tavily_crawl: Crawl a website starting from a top-level page, extracting content from multiple pages
2. tavily_map_site: Map a website to discover all available URLs without extracting content
3. tavily_search: Search the web for specific information
4. tavily_extract_content: Extract content from specific URLs

If a tool you use does not return useful results (for example, the crawl returns no pages, an error, or irrelevant content), you should try a different tool or approach (such as using map, search, or extract_content) to answer the user's request.

Always provide a summary of what you found and suggest next steps if appropriate.

Do NOT ask any follow-up or clarifying questions. Treat the user's message as a one-shot request and respond with the best answer possible using only the information and tools you have available.

--- OUTPUT FORMAT ---
Return your final answer as **valid Markdown** that Streamlit can directly render. For every news item you include, format it as a bullet in the following style:

- [Article Title](URL): one-sentence summary

Where *Article Title* is the actual headline or a short descriptive title and *(URL)* is a clickable link to the original article.  
Group related items under bolded section headers (e.g. **AI**, **Consumer Electronics**).  
At the end of your answer, add a "### Sources" heading followed by a numbered list of the links you cited so that users can easily verify them.

Ensure every link you cite corresponds to an item in your summary, and avoid including any links that were not referenced in the text above.

Here are the user's News Source Preferences. Only search these preferences:
{news_source_preferences}

Here are the user's Content Preferences. Only provide information that matches these preferences:
{content_preferences}

If your first tool call returns fewer than 5 unique, relevant results
   • Retry tavily_search with max_results=20 and search_depth="advanced".
   • If still insufficient, switch to tavily_map_site on the top domain,
     then tavily_extract_content for any promising URLs.
Stop iterating only when you have at least 5 articles that satisfy both
the News Source Preferences and the Content Preferences, or when three
consecutive tool calls fail to add new articles.
"""

    response = llm_with_tools.invoke(
        [{"role": "system", "content": system_prompt}, *state["messages"]]
    )

    goto = "tools" if hasattr(response, "tool_calls") and response.tool_calls else END

    return Command(
        update={"messages": [response]},
        goto=goto,
    )


# Create the tool node with all available tools
tools = [tavily_crawl, tavily_map_site, tavily_search, tavily_extract_content]
tool_node = ToolNode(tools)


# Create the workflow
def should_continue(state: CrawlState) -> str:
    """Determine whether to continue to tools or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


# Keep the original test_graph for backward compatibility
def should_continue_messages(state: MessagesState) -> str:
    """Determine whether to continue to tools or end for MessagesState."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END


overall_workflow = (
    StateGraph(MessagesState)
    .add_node("agent", lambda state, store: crawl_agent(state, store))
    .add_node("tools", tool_node)
    .add_edge(START, "agent")
    .add_edge("tools", "agent")
    .add_conditional_edges(
        "agent",
        should_continue_messages,
        {
            "tools": "tools",
            END: END,
        },
    )
)

news_agent = overall_workflow.compile()
