import re
import pandas as pd


def clean_text(text):
    """
    Cleans support ticket text.
    """
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def classify_ticket_type(text):
    """
    Classifies support tickets into ticket types.
    """
    text = text.lower()

    ticket_keywords = {
        "Billing Issue": ["invoice", "billing", "charged", "payment", "subscription", "fee"],
        "Technical Problem": ["error", "bug", "crash", "not working", "failed", "issue"],
        "Refund Request": ["refund", "return", "money back", "cancel order"],
        "Account Access": ["login", "password", "account", "locked", "access", "sign in"],
        "Delivery Problem": ["delivery", "shipping", "late", "parcel", "tracking", "courier"],
        "Complaint": ["complaint", "angry", "unhappy", "terrible", "bad service"],
    }

    for ticket_type, keywords in ticket_keywords.items():
        for keyword in keywords:
            if keyword in text:
                return ticket_type

    return "General Question"


def detect_urgency(text):
    """
    Detects urgency level using keyword rules.
    """
    text = text.lower()

    urgent_keywords = ["urgent", "immediately", "asap", "right now", "cannot access", "emergency"]
    high_keywords = ["angry", "complaint", "not working", "failed", "refund now", "very disappointed"]
    medium_keywords = ["problem", "issue", "help", "late", "delay"]

    for keyword in urgent_keywords:
        if keyword in text:
            return "Urgent"

    for keyword in high_keywords:
        if keyword in text:
            return "High"

    for keyword in medium_keywords:
        if keyword in text:
            return "Medium"

    return "Low"


def route_ticket(ticket_type, urgency):
    """
    Routes ticket to the correct team.
    """
    route_map = {
        "Billing Issue": "Finance Team",
        "Technical Problem": "Technical Support",
        "Refund Request": "Refunds Team",
        "Account Access": "Account Support",
        "Delivery Problem": "Logistics Team",
        "Complaint": "Customer Relations",
        "General Question": "General Support",
    }

    team = route_map.get(ticket_type, "General Support")

    if urgency == "Urgent":
        return f"{team} - Priority Queue"

    return team


def analyse_ticket_dataframe(df, text_column):
    """
    Full ticket routing pipeline.
    """
    analysed_df = df.copy()

    analysed_df["clean_text"] = analysed_df[text_column].apply(clean_text)
    analysed_df["ticket_type"] = analysed_df["clean_text"].apply(classify_ticket_type)
    analysed_df["urgency"] = analysed_df["clean_text"].apply(detect_urgency)

    analysed_df["routed_team"] = analysed_df.apply(
        lambda row: route_ticket(row["ticket_type"], row["urgency"]),
        axis=1
    )

    return analysed_df


def create_ticket_summary_stats(analysed_df):
    """
    Creates basic ticket dashboard statistics.
    """
    stats = {
        "total_tickets": len(analysed_df),
        "urgent_count": int((analysed_df["urgency"] == "Urgent").sum()),
        "high_count": int((analysed_df["urgency"] == "High").sum()),
        "ticket_type_counts": analysed_df["ticket_type"].value_counts(),
        "urgency_counts": analysed_df["urgency"].value_counts(),
        "team_counts": analysed_df["routed_team"].value_counts(),
    }

    return stats


def build_ticket_ai_prompt(analysed_df):
    """
    Builds a prompt for Groq to generate ticket routing insights.
    """
    total = len(analysed_df)

    ticket_counts = analysed_df["ticket_type"].value_counts().to_dict()
    urgency_counts = analysed_df["urgency"].value_counts().to_dict()
    team_counts = analysed_df["routed_team"].value_counts().to_dict()

    urgent_examples = analysed_df[
        analysed_df["urgency"].isin(["Urgent", "High"])
    ].head(5)

    examples_text = ""

    for _, row in urgent_examples.iterrows():
        examples_text += f"- {row['clean_text']} | Type: {row['ticket_type']} | Urgency: {row['urgency']} | Team: {row['routed_team']}\n"

    prompt = f"""
You are analysing customer support tickets.

Total tickets:
{total}

Ticket type distribution:
{ticket_counts}

Urgency distribution:
{urgency_counts}

Team routing distribution:
{team_counts}

Examples of urgent or high priority tickets:
{examples_text}

Write a clear support operations summary with:
1. Main ticket issues
2. Most overloaded teams
3. Urgent risks
4. Recommended support actions
"""

    return prompt


def build_suggested_response_prompt(ticket_text, ticket_type, urgency, routed_team):
    """
    Builds a prompt for generating a suggested customer support response.
    """
    prompt = f"""
Write a professional customer support response for this ticket.

Ticket:
{ticket_text}

Ticket type:
{ticket_type}

Urgency:
{urgency}

Routed team:
{routed_team}

Rules:
1. Be polite and helpful.
2. Keep it short.
3. Acknowledge the issue.
4. Do not promise something unrealistic.
"""

    return prompt