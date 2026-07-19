import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="AI News Summarizer",
    page_icon="📰",
    layout="wide"
)

st.title("📰 AI News Summarizer")
st.write("Search latest news and summarize it using Mistral AI.")

# Search query
query = st.text_input(
    "Enter News Topic",
    value="Latest AI news of 2026"
)

max_results = st.slider(
    "Number of Search Results",
    min_value=1,
    max_value=10,
    value=5
)

# Button
if st.button("Search & Summarize"):

    with st.spinner("Searching latest news..."):

        # Tavily Search
        search_tool = TavilySearchResults(max_results=max_results)
        news_result = search_tool.run(query)

    with st.spinner("Generating Summary..."):

        llm = ChatMistralAI(model="mistral-small-2506")

        prompt = ChatPromptTemplate.from_template(
            """
You are an AI News Assistant.

Summarize the following news into:
- Bullet points
- Easy English
- Mention important companies
- Mention important dates if available
- Keep summary short.

News:
{news}
"""
        )

        chain = prompt | llm | StrOutputParser()

        summary = chain.invoke({"news": news_result})

    st.success("Summary Generated")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📰 Raw Search Result")
        st.write(news_result)

    with col2:
        st.subheader("🤖 AI Summary")
        st.markdown(summary)

    with st.expander("Tool Information"):
        st.write("Tool Name:", search_tool.name)
        st.write("Description:", search_tool.description)
        st.write("Arguments:")
        st.json(search_tool.args)