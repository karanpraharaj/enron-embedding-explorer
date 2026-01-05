#!/usr/bin/env python3
"""
Generate embeddings for Enron email corpus.

This script:
1. Downloads/loads the Enron email dataset
2. Samples and preprocesses emails
3. Generates embeddings using sentence-transformers
4. Applies UMAP for 2D projection
5. Outputs JSON for the web visualization

Usage:
    pip install sentence-transformers umap-learn pandas numpy
    python generate_embeddings.py --sample-size 5000 --output ../data/embeddings.json
"""

import argparse
import json
import os
import re
import email
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

# Optional imports with graceful degradation
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("Warning: sentence-transformers not installed. Install with: pip install sentence-transformers")

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: umap-learn not installed. Install with: pip install umap-learn")


# ============================================
# Configuration
# ============================================
DEPARTMENTS = {
    'legal': ['legal', 'attorney', 'counsel', 'compliance'],
    'trading': ['trading', 'trader', 'desk', 'market'],
    'executive': ['ceo', 'cfo', 'president', 'executive', 'director'],
    'finance': ['finance', 'accounting', 'treasury', 'budget'],
    'operations': ['operations', 'logistics', 'supply', 'pipeline']
}

TOPIC_KEYWORDS = {
    'Energy Markets': ['price', 'gas', 'power', 'energy', 'market', 'trade', 'deal'],
    'Legal/Contracts': ['contract', 'agreement', 'legal', 'attorney', 'lawsuit', 'compliance'],
    'Internal Comms': ['meeting', 'schedule', 'team', 'update', 'fyi', 'reminder'],
    'Financial': ['budget', 'revenue', 'cost', 'profit', 'financial', 'earnings'],
    'Technical': ['system', 'software', 'server', 'database', 'network', 'technical'],
    'Personal': ['lunch', 'vacation', 'holiday', 'birthday', 'personal', 'family']
}


# ============================================
# Email Processing
# ============================================
def parse_email_file(filepath: str) -> Dict:
    """Parse a single email file from the Enron corpus."""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            msg = email.message_from_file(f)

        body = ''
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == 'text/plain':
                    body = part.get_payload(decode=True)
                    if isinstance(body, bytes):
                        body = body.decode('utf-8', errors='ignore')
                    break
        else:
            body = msg.get_payload(decode=True)
            if isinstance(body, bytes):
                body = body.decode('utf-8', errors='ignore')

        return {
            'subject': msg.get('Subject', ''),
            'sender': extract_name(msg.get('From', '')),
            'to': extract_name(msg.get('To', '')),
            'date': msg.get('Date', ''),
            'body': clean_body(body) if body else ''
        }
    except Exception as e:
        return None


def extract_name(email_str: str) -> str:
    """Extract name from email address string."""
    if not email_str:
        return 'Unknown'
    # Try to extract name before @ or use full string
    match = re.search(r'([^<@]+?)(?:\s*<|@)', email_str)
    if match:
        name = match.group(1).strip().strip('"')
        return name.title() if name else email_str.split('@')[0].title()
    return email_str.split('@')[0].title()


def clean_body(text: str) -> str:
    """Clean email body text."""
    if not text:
        return ''
    # Remove forwarded message headers
    text = re.sub(r'-{2,}.*?Forwarded.*?-{2,}', '', text, flags=re.DOTALL | re.IGNORECASE)
    # Remove reply headers
    text = re.sub(r'On .+? wrote:', '', text)
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Truncate
    return text[:1000].strip()


def classify_department(email_data: Dict) -> str:
    """Classify email by department based on sender/content."""
    sender = email_data.get('sender', '').lower()
    body = email_data.get('body', '').lower()

    for dept, keywords in DEPARTMENTS.items():
        for kw in keywords:
            if kw in sender or kw in body[:200]:
                return dept.title()
    return 'Other'


def classify_topic(email_data: Dict) -> str:
    """Classify email by topic based on content."""
    text = f"{email_data.get('subject', '')} {email_data.get('body', '')[:500]}".lower()

    scores = {}
    for topic, keywords in TOPIC_KEYWORDS.items():
        scores[topic] = sum(1 for kw in keywords if kw in text)

    if max(scores.values()) > 0:
        return max(scores, key=scores.get)
    return 'Other'


# ============================================
# Embedding Generation
# ============================================
def generate_embeddings(texts: List[str], model_name: str = 'all-MiniLM-L6-v2') -> np.ndarray:
    """Generate embeddings using sentence-transformers."""
    if not HAS_SENTENCE_TRANSFORMERS:
        raise ImportError("sentence-transformers is required for embedding generation")

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Generating embeddings for {len(texts)} documents...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

    return embeddings


def apply_umap(embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Apply UMAP dimensionality reduction."""
    if not HAS_UMAP:
        raise ImportError("umap-learn is required for dimensionality reduction")

    print(f"Applying UMAP projection to {n_components}D...")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        metric='cosine',
        random_state=42
    )
    projected = reducer.fit_transform(embeddings)

    return projected


# ============================================
# Main Processing
# ============================================
def load_enron_corpus(corpus_path: str, sample_size: int = 5000) -> List[Dict]:
    """Load emails from Enron corpus directory."""
    emails = []
    corpus_dir = Path(corpus_path)

    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus not found at {corpus_path}")

    print(f"Scanning {corpus_path} for emails...")

    # Walk through all subdirectories
    email_files = list(corpus_dir.rglob('*.'))  # Enron emails have no extension
    email_files = [f for f in corpus_dir.rglob('*') if f.is_file() and not f.name.startswith('.')]

    print(f"Found {len(email_files)} potential email files")

    # Sample if needed
    if len(email_files) > sample_size:
        import random
        random.seed(42)
        email_files = random.sample(email_files, sample_size * 2)  # Over-sample to account for failures

    for filepath in email_files[:sample_size * 2]:
        if len(emails) >= sample_size:
            break

        parsed = parse_email_file(str(filepath))
        if parsed and parsed['body'] and len(parsed['body']) > 50:
            parsed['department'] = classify_department(parsed)
            parsed['topic'] = classify_topic(parsed)
            emails.append(parsed)

    print(f"Successfully parsed {len(emails)} emails")
    return emails[:sample_size]


def create_sample_data() -> Dict:
    """Create sample data for testing without the full corpus."""
    print("Creating sample data for demonstration...")

    sample_emails = [
        {
            "subject": "California Power Crisis - Urgent Update",
            "sender": "Kenneth Lay",
            "to": "All Employees",
            "date": "Dec 15, 2000",
            "body": "As you are aware, California is experiencing significant power supply issues. Our trading desk has been actively managing our positions in the western markets. Please refer all media inquiries to our communications team.",
            "department": "Executive",
            "topic": "Energy Markets"
        },
        {
            "subject": "RE: Natural Gas Swap Agreement",
            "sender": "Legal Department",
            "to": "Trading Desk",
            "date": "Jan 8, 2001",
            "body": "Attached please find the revised swap agreement for your review. The counterparty has agreed to our proposed modifications to the termination clause. Please sign and return by end of week.",
            "department": "Legal",
            "topic": "Legal/Contracts"
        },
        {
            "subject": "Q4 Financial Results Preview",
            "sender": "Andrew Fastow",
            "to": "Executive Team",
            "date": "Jan 20, 2001",
            "body": "Our preliminary Q4 numbers are looking strong. Revenue from wholesale services exceeded projections by 12%. The special purpose entities continue to perform as expected. Full report to follow.",
            "department": "Finance",
            "topic": "Financial"
        },
        {
            "subject": "Team lunch Friday",
            "sender": "Sally Beck",
            "to": "Operations Team",
            "date": "Feb 2, 2001",
            "body": "Hey everyone! Let's do lunch this Friday at the usual place to celebrate finishing the Q1 planning cycle. My treat. Let me know if you can make it!",
            "department": "Operations",
            "topic": "Personal"
        },
        {
            "subject": "West Power Position Update",
            "sender": "Tim Belden",
            "to": "Trading Management",
            "date": "Feb 15, 2001",
            "body": "Current west coast power position summary: We are long 500 MW for Feb delivery and have secured additional transmission capacity for March. Market conditions remain favorable for our strategy.",
            "department": "Trading",
            "topic": "Energy Markets"
        },
        {
            "subject": "System Maintenance Window - Feb 20",
            "sender": "IT Infrastructure",
            "to": "All Users",
            "date": "Feb 18, 2001",
            "body": "Scheduled maintenance on the trading system database will occur Sunday Feb 20 from 2am-6am CST. All systems should be fully operational by market open Monday. Please save all work before leaving Friday.",
            "department": "Operations",
            "topic": "Technical"
        },
        {
            "subject": "Forward Contract Documentation",
            "sender": "Mark Taylor",
            "to": "Legal Review",
            "date": "Mar 5, 2001",
            "body": "Please review the attached forward contract for natural gas delivery. We need confirmation that the force majeure clause adequately protects our interests given recent market volatility.",
            "department": "Legal",
            "topic": "Legal/Contracts"
        },
        {
            "subject": "Meeting Request: Quarterly Review",
            "sender": "Jeff Skilling",
            "to": "Division Heads",
            "date": "Mar 12, 2001",
            "body": "Please block your calendars for the quarterly business review on March 28th. Each division should prepare a 15-minute presentation covering YTD performance and Q2 outlook.",
            "department": "Executive",
            "topic": "Internal Comms"
        },
        {
            "subject": "Electricity Price Forecast Model",
            "sender": "Research Team",
            "to": "Trading Analytics",
            "date": "Mar 20, 2001",
            "body": "We've updated our electricity price forecast model with the latest weather data and demand projections. The model now predicts higher volatility in April due to expected temperature swings.",
            "department": "Trading",
            "topic": "Energy Markets"
        },
        {
            "subject": "Budget Reallocation Request",
            "sender": "Finance Department",
            "to": "Cost Center Managers",
            "date": "Apr 1, 2001",
            "body": "Due to revised revenue projections, we are asking all departments to identify potential cost savings of 5%. Please submit your proposals by April 15th for executive review.",
            "department": "Finance",
            "topic": "Financial"
        },
        {
            "subject": "California Regulatory Filing",
            "sender": "Government Affairs",
            "to": "Legal Team",
            "date": "Apr 10, 2001",
            "body": "FERC has requested additional documentation regarding our California trading activities. Please compile all relevant records from Q4 2000 and Q1 2001 for submission.",
            "department": "Legal",
            "topic": "Legal/Contracts"
        },
        {
            "subject": "Happy Birthday Mike!",
            "sender": "Trading Floor",
            "to": "Mike Grigsby",
            "date": "Apr 15, 2001",
            "body": "Happy birthday! Cake in the break room at 3pm. Don't be late - last time you missed your own party! Hope you have a great day.",
            "department": "Trading",
            "topic": "Personal"
        },
        {
            "subject": "Pipeline Capacity Constraints",
            "sender": "Gas Operations",
            "to": "Commercial Team",
            "date": "May 1, 2001",
            "body": "We're seeing significant constraints on the SoCal border. Available capacity has dropped 15% due to maintenance. Recommend hedging physical positions accordingly.",
            "department": "Operations",
            "topic": "Energy Markets"
        },
        {
            "subject": "Summer Intern Onboarding",
            "sender": "HR Department",
            "to": "Department Managers",
            "date": "May 10, 2001",
            "body": "Summer interns will arrive June 1st. Please ensure workspace is ready and initial projects are identified. Orientation schedule attached.",
            "department": "Other",
            "topic": "Internal Comms"
        },
        {
            "subject": "Risk Management Report",
            "sender": "Risk Control",
            "to": "Executive Committee",
            "date": "May 20, 2001",
            "body": "Monthly risk report attached. VaR remains within approved limits. Notable increase in credit exposure to certain California counterparties - recommend monitoring closely.",
            "department": "Finance",
            "topic": "Financial"
        }
    ]

    # Generate 200 more synthetic emails by varying the samples
    import random
    random.seed(42)

    subjects_energy = [
        "Power Market Update", "Gas Trading Summary", "West Coast Position",
        "Price Alert: California", "Transmission Rights", "Generation Outage Report",
        "Market Intelligence", "Supply/Demand Analysis", "Weather Impact Assessment",
        "Congestion Report"
    ]
    subjects_legal = [
        "Contract Review Required", "Compliance Update", "Regulatory Filing",
        "Agreement Amendment", "Legal Opinion Request", "Settlement Terms",
        "Litigation Update", "Policy Change Notice", "Audit Documentation",
        "Terms and Conditions"
    ]
    subjects_internal = [
        "Team Meeting", "Project Update", "FYI", "Quick Question",
        "Action Required", "Please Review", "Follow Up", "Reminder",
        "Status Report", "Weekly Summary"
    ]

    senders = [
        "John Lavorato", "Louise Kitchen", "Greg Whalley", "David Delainey",
        "Vince Kaminski", "Richard Shapiro", "James Steffes", "Steven Kean",
        "Mark Haedicke", "Elizabeth Sager", "Sara Shackleton", "Tana Jones"
    ]

    departments = ["Trading", "Legal", "Executive", "Finance", "Operations", "Other"]
    topics = list(TOPIC_KEYWORDS.keys())

    extended_emails = sample_emails.copy()

    for i in range(185):
        topic = random.choice(topics)
        dept = random.choice(departments)

        if topic == "Energy Markets":
            subj = random.choice(subjects_energy)
        elif topic == "Legal/Contracts":
            subj = random.choice(subjects_legal)
        else:
            subj = random.choice(subjects_internal)

        extended_emails.append({
            "subject": f"{subj} - {random.randint(1, 1000)}",
            "sender": random.choice(senders),
            "to": random.choice(senders),
            "date": f"{random.choice(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct'])} {random.randint(1, 28)}, 2001",
            "body": f"This is a sample email regarding {topic.lower()}. " * random.randint(3, 8),
            "department": dept,
            "topic": topic
        })

    return extended_emails


def process_corpus(emails: List[Dict], output_path: str):
    """Process emails and generate embeddings."""

    # Prepare text for embedding
    texts = [
        f"{e.get('subject', '')} {e.get('body', '')[:500]}"
        for e in emails
    ]

    # Generate embeddings for each model
    embeddings_data = {}

    if HAS_SENTENCE_TRANSFORMERS and HAS_UMAP:
        # MiniLM embeddings
        minilm_embeddings = generate_embeddings(texts, 'all-MiniLM-L6-v2')
        minilm_projected = apply_umap(minilm_embeddings)
        embeddings_data['minilm'] = minilm_projected.tolist()

        # For demo, we'll use the same embeddings with slight perturbation for "legal" model
        # In production, you'd use an actual fine-tuned model
        print("Generating simulated fine-tuned embeddings...")
        np.random.seed(42)
        legal_projected = minilm_projected + np.random.randn(*minilm_projected.shape) * 0.5
        embeddings_data['legal'] = legal_projected.tolist()

    else:
        # Generate random embeddings for demo if dependencies not available
        print("Generating random embeddings for demonstration...")
        np.random.seed(42)
        n = len(emails)
        embeddings_data['minilm'] = (np.random.randn(n, 2) * 5).tolist()
        embeddings_data['legal'] = (np.random.randn(n, 2) * 5 + np.array([2, -1])).tolist()

    # Prepare output
    output = {
        'emails': emails,
        'embeddings': embeddings_data,
        'metadata': {
            'count': len(emails),
            'models': list(embeddings_data.keys()),
            'generated': '2025-01-05'
        }
    }

    # Write output
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Output written to {output_path}")
    return output


def main():
    parser = argparse.ArgumentParser(description='Generate embeddings for Enron corpus')
    parser.add_argument('--corpus', type=str, help='Path to Enron corpus directory')
    parser.add_argument('--sample-size', type=int, default=5000, help='Number of emails to sample')
    parser.add_argument('--output', type=str, default='../data/embeddings.json', help='Output JSON path')
    parser.add_argument('--use-sample', action='store_true', help='Use built-in sample data')

    args = parser.parse_args()

    if args.use_sample or not args.corpus:
        emails = create_sample_data()
    else:
        emails = load_enron_corpus(args.corpus, args.sample_size)

    process_corpus(emails, args.output)


if __name__ == '__main__':
    main()
