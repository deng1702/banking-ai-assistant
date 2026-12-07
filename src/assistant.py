import re
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# A small built-in demonstration dataset. For actual research,
# replace it with your CLINC150 or banking dataset.
TRAINING = {
    "cash_withdrawal": [
        "I need to withdraw cash", "where can I get cash", "cash machine is not working",
        "how do I take money out", "I want to withdraw money from my account",
    ],
    "cash_deposit": [
        "I want to deposit cash", "how can I put cash into my account",
        "where can I deposit money", "cash deposit at an ATM",
    ],
    "cash_balance": [
        "what is my account balance", "how much money do I have",
        "check my current balance", "show the balance in my account",
    ],
    "cash_transfer": [
        "I need to transfer money", "send money to another account",
        "how do I make a bank transfer", "transfer funds to my friend",
    ],
    "cash_payment": [
        "I want to pay a bill", "how can I make a payment",
        "pay my electricity bill", "my bill payment did not go through",
    ],
    "cash_card_lost": [
        "I lost my debit card", "my bank card is missing",
        "I cannot find my credit card", "please block my lost card",
    ],
    "cash_card_stolen": [
        "my card was stolen", "someone stole my bank card",
        "my wallet with my card was stolen",
    ],
    "cash_card_damaged": [
        "my card is damaged", "the chip on my card is broken",
        "my debit card does not work",
    ],
    "cash_card_delivery": [
        "where is my new card", "when will my card arrive",
        "track my replacement card", "my card has not been delivered",
    ],
    "cash_card_activate": [
        "how do I activate my card", "activate my new debit card",
        "my new card needs activation",
    ],
    "cash_pin_reset": [
        "I forgot my pin", "how can I reset my card pin",
        "I need a new PIN", "change my debit card pin",
    ],
    "cash_pin_blocked": [
        "my pin is blocked", "I entered the wrong pin too many times",
        "my card pin does not work anymore",
    ],
    "cash_transaction_unknown": [
        "I do not recognize this transaction", "there is an unknown payment",
        "what is this charge on my account", "I did not make this purchase",
    ],
    "cash_transaction_dispute": [
        "I want to dispute a transaction", "please reverse this payment",
        "I was charged incorrectly", "I need to report a wrong transaction",
    ],
    "cash_refund": [
        "where is my refund", "I am waiting for a refund",
        "when will the money be returned", "my refund has not arrived",
    ],
    "cash_overdraft": [
        "why is my account overdrawn", "I have an overdraft",
        "explain my negative balance",
    ],
    "cash_fee": [
        "why was I charged a fee", "what are your bank fees",
        "I do not understand this service charge",
    ],
    "cash_interest": [
        "what interest rate do you offer", "how much interest will I earn",
        "explain the interest on my account",
    ],
    "cash_loan": [
        "I want to apply for a loan", "how can I get a personal loan",
        "what are the requirements for a loan",
    ],
    "cash_loan_payment": [
        "how much do I owe on my loan", "make a loan repayment",
        "when is my next loan payment due",
    ],
    "cash_mortgage": [
        "I want information about a mortgage", "how do I apply for a home loan",
        "what mortgage options are available",
    ],
    "cash_credit_limit": [
        "increase my credit limit", "what is my credit card limit",
        "can I get a higher card limit",
    ],
    "cash_credit_payment": [
        "pay my credit card bill", "when is my credit card payment due",
        "how much do I owe on my credit card",
    ],
    "cash_account_open": [
        "I want to open a bank account", "how can I create a new account",
        "open a checking account for me",
    ],
    "cash_account_close": [
        "I want to close my account", "how do I cancel my bank account",
        "please close my current account",
    ],
    "cash_account_statement": [
        "I need a bank statement", "download my account statement",
        "send me a statement for last month",
    ],
    "cash_account_details": [
        "what is my account number", "where can I find my IBAN",
        "show me my bank account details",
    ],
    "cash_online_banking": [
        "I cannot log in to online banking", "the banking app will not open",
        "I have trouble accessing my online account",
    ],
    "cash_password_reset": [
        "I forgot my online banking password", "reset my password",
        "I cannot remember my login password",
    ],
    "cash_branch_hours": [
        "what time does the branch open", "when are you open",
        "tell me your branch opening hours",
    ],
}

RESPONSES = {
    "cash_withdrawal": "You can withdraw cash at an ATM or at a bank branch.",
    "cash_deposit": "You can deposit cash at a branch or at an ATM that supports cash deposits.",
    "cash_balance": "You can check your balance using your bank's official mobile app or online banking.",
    "cash_transfer": "You can usually transfer money using your bank's official app or online banking. Check the recipient details before confirming.",
    "cash_payment": "You can usually pay bills in the Payments section of your bank's official app.",
    "cash_card_lost": "If your card is lost, block it immediately through an official bank channel and contact your bank.",
    "cash_card_stolen": "If your card was stolen, block it immediately and notify your bank. Contact the police if necessary.",
    "cash_card_damaged": "Contact your bank to ask about replacing your damaged card.",
    "cash_card_delivery": "You can usually check your card delivery status in the app or by contacting customer support.",
    "cash_card_activate": "Activate your card only through your bank's official app, an ATM, or the bank's instructions.",
    "cash_pin_reset": "Change or reset your PIN only through official bank channels. Never share your PIN.",
    "cash_pin_blocked": "Contact your bank through an official channel to find out how to unblock your PIN.",
    "cash_transaction_unknown": "If you do not recognize a transaction, block your card if you suspect fraud and notify your bank immediately.",
    "cash_transaction_dispute": "You can dispute a transaction through your bank's official channels. Have the transaction date and amount ready, but do not share full card details here.",
    "cash_refund": "Refund times depend on the merchant and payment provider. Check the status with the merchant and your bank.",
    "cash_overdraft": "Check your transaction details and overdraft terms in your bank's official app, or contact your bank.",
    "cash_fee": "Fee details are usually listed in your bank's fee schedule and account statement. Contact your bank if you need clarification.",
    "cash_interest": "Current interest rates depend on the product and the bank's terms. Check the bank's official rates.",
    "cash_loan": "Loan terms depend on the bank and your financial situation. Apply only through an official channel.",
    "cash_loan_payment": "Check your loan repayment schedule and amount in your bank's official app or your loan agreement.",
    "cash_mortgage": "Check mortgage terms on your bank's official website or speak with a mortgage adviser.",
    "cash_credit_limit": "You can check whether your credit limit can be changed in the app or by contacting your bank.",
    "cash_credit_payment": "Check your credit card payment amount and due date in your bank's official app.",
    "cash_account_open": "You can open an account through your bank's official website, app, or branch.",
    "cash_account_close": "Contact your bank to close your account. First, check your balance and any recurring payments.",
    "cash_account_statement": "You can usually download an account statement for the required period through online banking.",
    "cash_account_details": "You can find your account details in your bank's official app or banking documents.",
    "cash_online_banking": "Check your internet connection and use your bank's official website or app. Do not follow suspicious links.",
    "cash_password_reset": "Reset your password only through your bank's official website or app.",
    "cash_branch_hours": "Opening hours vary by branch. Check the schedule on your bank's official website.",
}

INTENTS = list(TRAINING.keys())

class BankAssistant:
    def __init__(self):
        texts, labels = [], []
        for label, examples in TRAINING.items():
            texts.extend(examples)
            labels.extend([label] * len(examples))
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, strip_accents="unicode")
        X = self.vectorizer.fit_transform(texts)
        self.model = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
        self.model.fit(X, labels)

    def _rules(self, text):
        t = text.lower()
        patterns = [
            (r"\b(stolen|theft|robbed)\b", "cash_card_stolen"),
            (r"\b(lost|missing)\b.*\b(card|wallet)\b|\b(card|wallet)\b.*\b(lost|missing)\b", "cash_card_lost"),
            (r"\b(unknown|don't recognize|do not recognize|unauthorized)\b", "cash_transaction_unknown"),
            (r"\b(refund|money back)\b", "cash_refund"),
            (r"\b(pin)\b.*\b(block|blocked)\b", "cash_pin_blocked"),
            (r"\b(reset|forgot|change)\b.*\b(pin)\b", "cash_pin_reset"),
            (r"\b(password|passcode)\b", "cash_password_reset"),
            (r"\b(balance)\b", "cash_balance"),
            (r"\b(transfer|send money)\b", "cash_transfer"),
            (r"\b(loan|borrow)\b", "cash_loan"),
            (r"\b(mortgage|home loan)\b", "cash_mortgage"),
            (r"\b(statement)\b", "cash_account_statement"),
            (r"\b(branch|opening hours|open today)\b", "cash_branch_hours"),
        ]
        for pattern, intent in patterns:
            if re.search(pattern, t):
                return intent
        return None

    def predict(self, text, model="TF-IDF + Logistic Regression", threshold=0.45):
        if model == "Rule-based":
            intent = self._rules(text)
            confidence = 0.90 if intent else 0.0
        else:
            probs = self.model.predict_proba(self.vectorizer.transform([text]))[0]
            idx = probs.argmax()
            intent = self.model.classes_[idx]
            confidence = float(probs[idx])

        if not intent or confidence < threshold:
            return {
                "intent": "out_of_scope / low confidence",
                "confidence": confidence,
                "status": "needs_clarification",
                "response": "I cannot confidently identify your request yet. Please rephrase it or contact your bank's official support.",
            }
        return {
            "intent": intent,
            "confidence": confidence,
            "status": "classified",
            "response": RESPONSES.get(intent, "Пожалуйста, обратитесь в банк через официальный канал."),
        }
