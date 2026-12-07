
import re

TRAINING = {
    "cash_withdrawal": [
        "I need to withdraw cash",
        "Where can I get cash?",
        "How do I take money out?",
    ],
    "cash_deposit": [
        "I want to deposit cash",
        "How can I put money into my account?",
    ],
    "cash_balance": [
        "What is my account balance?",
        "How much money do I have?",
        "Check my current balance",
        "What is my balance?",
        "Check my balance",
    ],
    "cash_transfer": [
        "I need to transfer money",
        "Send money to another account",
        "How do I make a bank transfer?",
    ],
    "cash_payment": [
        "I want to pay a bill",
        "How can I make a payment?",
        "Pay my electricity bill",
    ],
    "cash_card_lost": [
        "I lost my debit card",
        "My bank card is missing",
        "I cannot find my credit card",
    ],
    "cash_card_stolen": [
        "My card was stolen",
        "Someone stole my bank card",
    ],
    "cash_card_damaged": [
        "My card is damaged",
        "My debit card does not work",
    ],
    "cash_card_activate": [
        "How do I activate my card?",
        "Activate my new debit card",
    ],
    "cash_pin_reset": [
        "I forgot my PIN",
        "How can I reset my PIN?",
        "I need a new PIN",
    ],
    "cash_transaction_unknown": [
        "I do not recognize this transaction",
        "There is an unknown payment",
    ],
    "cash_refund": [
        "Where is my refund?",
        "I am waiting for a refund",
    ],
    "cash_loan": [
        "I want to apply for a loan",
        "How can I get a personal loan?",
    ],
    "cash_mortgage": [
        "I want information about a mortgage",
        "How do I apply for a home loan?",
    ],
    "cash_account_statement": [
        "I need a bank statement",
        "Download my account statement",
    ],
    "cash_password_reset": [
        "I forgot my online banking password",
        "Reset my password",
    ],
    "cash_branch_hours": [
        "What time does the branch open?",
        "What are your opening hours?",
    ],
}

RESPONSES = {
    "cash_withdrawal": "You can withdraw cash at an ATM or at a bank branch.",
    "cash_deposit": "You can deposit cash at a branch or at an ATM that supports cash deposits.",
    "cash_balance": "You can check your balance using your bank's official mobile app or online banking.",
    "cash_transfer": "You can make a bank transfer using your bank's official app or online banking. Always check the recipient details before confirming.",
    "cash_payment": "You can usually pay bills in the Payments section of your bank's official app.",
    "cash_card_lost": "If your card is lost, block it immediately using your bank's official channel and contact your bank.",
    "cash_card_stolen": "If your card was stolen, block it immediately and contact your bank.",
    "cash_card_damaged": "Contact your bank to ask about replacing your damaged card.",
    "cash_card_activate": "Activate your card only through your bank's official app, ATM, or instructions.",
    "cash_pin_reset": "Reset your PIN only through official bank channels. Never share your PIN.",
    "cash_transaction_unknown": "If you do not recognize a transaction, contact your bank immediately.",
    "cash_refund": "Refund times depend on the merchant and payment provider. Check with the merchant and your bank.",
    "cash_loan": "Loan conditions depend on your bank and financial situation. Apply only through official bank channels.",
    "cash_mortgage": "Contact your bank or visit its official website for current mortgage information.",
    "cash_account_statement": "You can usually download your bank statement through online banking.",
    "cash_password_reset": "Reset your password only through your bank's official website or mobile app.",
    "cash_branch_hours": "Branch opening hours vary. Check your bank's official website.",
}

INTENTS = list(TRAINING.keys())


class BankAssistant:

    def _rules(self, text):
        text = text.lower()

        patterns = [
            (r"\b(stolen|theft|robbed)\b", "cash_card_stolen"),
            (r"\b(lost|missing)\b.*\b(card|wallet)\b|\bi lost my debit card\b", "cash_card_lost"),
            (r"\b(unknown|don't recognize|do not recognize|unauthorized)\b", "cash_transaction_unknown"),
            (r"\b(refund|money back)\b", "cash_refund"),
            (r"\b(reset|forgot|change)\b.*\b(pin)\b", "cash_pin_reset"),
            (r"\b(password|passcode)\b", "cash_password_reset"),
            (r"\b(balance)\b|how much money do i have", "cash_balance"),
            (r"\b(transfer|send money)\b", "cash_transfer"),
            (r"\b(loan|borrow)\b", "cash_loan"),
            (r"\b(mortgage|home loan)\b", "cash_mortgage"),
            (r"\b(statement)\b", "cash_account_statement"),
            (r"\b(branch|opening hours|open today)\b", "cash_branch_hours"),
            (r"\b(deposit)\b", "cash_deposit"),
            (r"\b(withdraw|withdrawal)\b", "cash_withdrawal"),
            (r"\b(pay|payment|bill)\b", "cash_payment"),
            (r"\bactivate\b.*\bcard\b", "cash_card_activate"),
        ]

        for pattern, intent in patterns:
            if re.search(pattern, text):
                return intent

        return None

    def predict(self, text):
        intent = self._rules(text)

        if intent:
            return {
                "intent": intent,
                "confidence": 0.95,
                "status": "classified",
                "response": RESPONSES[intent],
            }

        return {
            "intent": "out_of_scope / low confidence",
            "confidence": 0.0,
            "status": "needs_clarification",
            "response": "I'm not sure I understood your request. Please rephrase it or contact your bank's official support.",
        }

    def reply(self, text):
        return self.predict(text)
