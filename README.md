# CustomerSense AI

CustomerSense AI is an NLP-powered dashboard for customer feedback intelligence and support ticket routing.

The project helps businesses analyse customer reviews, detect sentiment, classify feedback categories, identify urgent support tickets, route tickets to the correct team, and generate AI-powered business summaries using the Groq API.

This project is built as an industry-relevant NLP portfolio project using Python and Streamlit.

---

## Project Overview

CustomerSense AI has two main modules:

1. **Customer Feedback Intelligence**
   - Analyses customer reviews or feedback.
   - Detects sentiment.
   - Classifies feedback into business categories.
   - Extracts top keywords.
   - Generates business insights.

2. **Support Ticket Routing**
   - Classifies support tickets.
   - Detects urgency levels.
   - Routes tickets to the correct support team.
   - Generates support operation summaries.
   - Generates suggested customer support responses.

The project is designed in a clean pipeline structure so each part of the system is easy to understand and maintain.

---

## Features

### Customer Feedback Intelligence

- Upload customer feedback CSV files.
- Preview uploaded dataset.
- Select the feedback text column.
- Clean customer feedback text.
- Detect sentiment using VADER.
- Classify feedback into categories such as:
  - Delivery
  - Product Quality
  - Price
  - Customer Service
  - Refund
  - Website/App Issue
  - Other
- Extract top keywords from feedback.
- Show sentiment distribution.
- Show feedback category distribution.
- Display negative feedback examples.
- Generate AI-powered business summary using Groq.
- Download analysed feedback as a CSV file.

### Support Ticket Routing

- Upload support ticket CSV files.
- Preview uploaded dataset.
- Select the ticket text column.
- Clean ticket text.
- Classify tickets into types such as:
  - Billing Issue
  - Technical Problem
  - Refund Request
  - Account Access
  - Delivery Problem
  - Complaint
  - General Question
- Detect urgency levels:
  - Low
  - Medium
  - High
  - Urgent
- Route tickets to the correct team:
  - Finance Team
  - Technical Support
  - Refunds Team
  - Account Support
  - Logistics Team
  - Customer Relations
  - General Support
- Show ticket routing dashboard.
- Display urgent and high-priority tickets.
- Generate AI-powered support operations summary.
- Generate suggested customer support responses.
- Download routed tickets as a CSV file.

---

## Screenshots

Create a folder called `screenshots` and save your screenshots using the exact file names below.

### Home Page

![Home Page](screenshots/home.png)

### Feedback Upload

![Feedback Upload](screenshots/feedback-upload.png)

### Feedback Dashboard

![Feedback Dashboard](screenshots/feedback-dashboard.png)

### Ticket Routing Dashboard

![Ticket Routing Dashboard](screenshots/ticket-dashboard.png)

### AI Business Summary

![AI Business Summary](screenshots/ai-summary.png)

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web app interface |
| pandas | Data loading and processing |
| NLTK VADER | Sentiment analysis |
| matplotlib | Dashboard charts |
| Groq API | AI summaries and suggested responses |
| python-dotenv | Secure API key loading |
| GitHub | Version control and project hosting |

---

## Project Structure

```text
customersense-ai/
│
├── app.py
├── feedback_main.py
├── ticket_main.py
├── groq_utils.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── datasets/
│   ├── twitter_airline_sentiment.csv
│   └── customer_support_tickets.csv
│
└── screenshots/
    ├── home.png
    ├── feedback-upload.png
    ├── feedback-dashboard.png
    ├── ticket-dashboard.png
    └── ai-summary.png
```

## File Explanation
### app.py

This file contains the Streamlit user interface.

It handles:

- Page layout.
- Sidebar.
- CSV file upload.
- Dataset preview.
- Tabs for both modules.
- Buttons.
- Charts.
- Metrics.
- Download buttons.
- Displaying AI summaries and suggested responses.

### feedback_main.py

This file contains the pipeline for the Customer Feedback Intelligence module.

It handles:

- Text cleaning.
- VADER sentiment analysis.
- Feedback category classification.
- Keyword extraction.
- Feedback summary statistics.
- AI prompt creation for business insights.
- ticket_main.py

This file contains the pipeline for the Support 

### Ticket Routing module.

It handles:

- Text cleaning.
- Ticket type classification.
- Urgency detection.
- Team routing.
- Ticket summary statistics.
- AI prompt creation for support operations insights.
- AI prompt creation for suggested support responses.

### groq_utils.py

This file handles the Groq API connection.

It contains:

- Groq client setup.
- A reusable function for sending prompts to Groq.
- Model selection for AI summaries and response generation.

### requirements.txt

This file contains all required Python packages for the project.

### .env

This file stores the Groq API key.

Example:

GROQ_API_KEY=your_groq_api_key_here

This file should not be uploaded to GitHub.

### .gitignore

This file prevents private or unnecessary files from being uploaded to GitHub.

## How the Pipeline Works

### Customer Feedback Intelligence Pipeline

CSV Upload
→ Select Feedback Text Column
→ Clean Text
→ Sentiment Analysis
→ Feedback Category Classification
→ Keyword Extraction
→ Dashboard Visualisation
→ Groq Business Summary
→ Download Analysed CSV

### Support Ticket Routing Pipeline

CSV Upload
→ Select Ticket Text Column
→ Clean Text
→ Ticket Type Classification
→ Urgency Detection
→ Team Routing
→ Dashboard Visualisation
→ Groq Support Summary
→ Suggested Support Response
→ Download Routed CSV

## Datasets

This project uses two datasets.

### 1. Customer Feedback Dataset

#### Recommended dataset:

##### Twitter US Airline Sentiment

This dataset contains customer-style tweets about airline experiences. It includes sentiment labels such as positive, neutral, and negative, as well as negative reason categories.

##### Recommended file name:

datasets/twitter_airline_sentiment.csv

##### Recommended text column:

Ticket Description

This dataset is useful for:

- Sentiment analysis.
- Complaint category detection.
- Customer feedback analysis.
- Business insight generation.

### 2. Support Ticket Dataset

#### Recommended dataset:

##### Customer Support Ticket Dataset

This dataset contains customer support ticket-style text and is useful for ticket classification and routing.

##### Recommended file name:

datasets/customer_support_tickets.csv

Possible text columns depending on the dataset:

Ticket Text

This dataset is useful for:

- Support ticket classification.
- Urgency detection.
- Team routing.
- Support operations analysis.