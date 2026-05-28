import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from feedback_main import (
    download_nltk_resources,
    analyse_feedback_dataframe,
    create_feedback_summary_stats,
    extract_top_keywords,
    build_feedback_ai_prompt
)

from ticket_main import (
    analyse_ticket_dataframe,
    create_ticket_summary_stats,
    build_ticket_ai_prompt,
    build_suggested_response_prompt
)

from groq_utils import ask_groq


# -----------------------------
# Page settings
# -----------------------------
st.set_page_config(
    page_title="CustomerSense AI",
    page_icon="📊",
    layout="wide"
)

st.title("CustomerSense AI")
st.write("NLP dashboard for customer feedback intelligence and support ticket routing.")


# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("CustomerSense AI")
st.sidebar.write("Business-focused NLP analytics project.")

st.sidebar.markdown("---")

st.sidebar.subheader("Modules")
st.sidebar.write("""
1. Customer Feedback Intelligence
2. Support Ticket Routing
""")

st.sidebar.markdown("---")

st.sidebar.subheader("AI Settings")
groq_model = st.sidebar.selectbox(
    "Groq model",
    [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile"
    ]
)


# -----------------------------
# Helper function for charts
# -----------------------------
def show_bar_chart(series, title, xlabel, ylabel):
    fig, ax = plt.subplots()
    series.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    st.pyplot(fig)


# -----------------------------
# Download NLTK resource
# -----------------------------
download_nltk_resources()


# -----------------------------
# Tabs
# -----------------------------
tab1, tab2 = st.tabs([
    "Customer Feedback Intelligence",
    "Support Ticket Routing"
])


# -----------------------------
# Tab 1: Customer Feedback Intelligence
# -----------------------------
with tab1:
    st.header("Customer Feedback Intelligence")
    st.write("Upload customer feedback or reviews and generate NLP-based business insights.")

    feedback_file = st.file_uploader(
        "Upload feedback CSV",
        type="csv",
        key="feedback_file"
    )

    if feedback_file:
        feedback_df = pd.read_csv(feedback_file)

        st.subheader("Dataset Preview")
        st.dataframe(feedback_df.head())

        st.write(f"Rows: {feedback_df.shape[0]}")
        st.write(f"Columns: {feedback_df.shape[1]}")

        text_column = st.selectbox(
            "Select the feedback Ticket Description column",
            feedback_df.columns,
            key="feedback_text_column"
        )

        if st.button("Analyse Feedback"):
            analysed_feedback = analyse_feedback_dataframe(
                feedback_df,
                text_column
            )

            st.session_state["analysed_feedback"] = analysed_feedback

            st.success("Feedback analysis complete.")

        if "analysed_feedback" in st.session_state:
            analysed_feedback = st.session_state["analysed_feedback"]

            stats = create_feedback_summary_stats(analysed_feedback)
            top_keywords = extract_top_keywords(analysed_feedback["clean_text"])

            st.subheader("Feedback Dashboard")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Feedback", stats["total_feedback"])
            col2.metric("Positive", stats["positive_count"])
            col3.metric("Neutral", stats["neutral_count"])
            col4.metric("Negative", stats["negative_count"])

            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                show_bar_chart(
                    stats["sentiment_counts"],
                    "Sentiment Distribution",
                    "Sentiment",
                    "Count"
                )

            with col_chart2:
                show_bar_chart(
                    stats["top_categories"],
                    "Feedback Categories",
                    "Category",
                    "Count"
                )

            st.subheader("Top Keywords")
            st.write(top_keywords)

            st.subheader("Negative Feedback")
            st.dataframe(
                analysed_feedback[
                    analysed_feedback["sentiment"] == "Negative"
                ].head(20)
            )

            st.subheader("AI Business Summary")

            if st.button("Generate Feedback AI Summary"):
                try:
                    prompt = build_feedback_ai_prompt(
                        analysed_feedback,
                        top_keywords
                    )

                    with st.spinner("Generating AI business summary..."):
                        ai_summary = ask_groq(prompt, model=groq_model)

                    st.write(ai_summary)

                except Exception as e:
                    st.error("There was an error generating the AI summary.")
                    st.code(str(e))

            csv_data = analysed_feedback.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Analysed Feedback CSV",
                data=csv_data,
                file_name="analysed_feedback.csv",
                mime="text/csv"
            )


# -----------------------------
# Tab 2: Support Ticket Routing
# -----------------------------
with tab2:
    st.header("Support Ticket Routing")
    st.write("Upload support tickets and automatically classify, prioritise, and route them.")

    ticket_file = st.file_uploader(
        "Upload support ticket CSV",
        type="csv",
        key="ticket_file"
    )

    if ticket_file:
        ticket_df = pd.read_csv(ticket_file)

        st.subheader("Dataset Preview")
        st.dataframe(ticket_df.head())

        st.write(f"Rows: {ticket_df.shape[0]}")
        st.write(f"Columns: {ticket_df.shape[1]}")

        ticket_text_column = st.selectbox(
            "Select the ticket text column",
            ticket_df.columns,
            key="ticket_text_column"
        )

        if st.button("Analyse Tickets"):
            analysed_tickets = analyse_ticket_dataframe(
                ticket_df,
                ticket_text_column
            )

            st.session_state["analysed_tickets"] = analysed_tickets

            st.success("Ticket analysis complete.")

        if "analysed_tickets" in st.session_state:
            analysed_tickets = st.session_state["analysed_tickets"]

            stats = create_ticket_summary_stats(analysed_tickets)

            st.subheader("Ticket Routing Dashboard")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Tickets", stats["total_tickets"])
            col2.metric("Urgent Tickets", stats["urgent_count"])
            col3.metric("High Priority", stats["high_count"])

            col_chart1, col_chart2, col_chart3 = st.columns(3)

            with col_chart1:
                show_bar_chart(
                    stats["ticket_type_counts"],
                    "Ticket Types",
                    "Ticket Type",
                    "Count"
                )

            with col_chart2:
                show_bar_chart(
                    stats["urgency_counts"],
                    "Urgency Levels",
                    "Urgency",
                    "Count"
                )

            with col_chart3:
                show_bar_chart(
                    stats["team_counts"],
                    "Routed Teams",
                    "Team",
                    "Count"
                )

            st.subheader("Urgent and High Priority Tickets")
            st.dataframe(
                analysed_tickets[
                    analysed_tickets["urgency"].isin(["Urgent", "High"])
                ].head(20)
            )

            st.subheader("AI Support Operations Summary")

            if st.button("Generate Ticket AI Summary"):
                try:
                    prompt = build_ticket_ai_prompt(analysed_tickets)

                    with st.spinner("Generating AI support summary..."):
                        ai_summary = ask_groq(prompt, model=groq_model)

                    st.write(ai_summary)

                except Exception as e:
                    st.error("There was an error generating the AI summary.")
                    st.code(str(e))

            st.subheader("Generate Suggested Response")

            selected_ticket_index = st.number_input(
                "Enter ticket row number",
                min_value=0,
                max_value=len(analysed_tickets) - 1,
                value=0
            )

            if st.button("Generate Suggested Response"):
                try:
                    selected_ticket = analysed_tickets.iloc[selected_ticket_index]

                    prompt = build_suggested_response_prompt(
                        ticket_text=selected_ticket["clean_text"],
                        ticket_type=selected_ticket["ticket_type"],
                        urgency=selected_ticket["urgency"],
                        routed_team=selected_ticket["routed_team"]
                    )

                    with st.spinner("Generating suggested response..."):
                        suggested_response = ask_groq(prompt, model=groq_model)

                    st.write(suggested_response)

                except Exception as e:
                    st.error("There was an error generating the suggested response.")
                    st.code(str(e))

            csv_data = analysed_tickets.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Routed Tickets CSV",
                data=csv_data,
                file_name="routed_tickets.csv",
                mime="text/csv"
            )