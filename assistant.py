import re
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Небольшой встроенный демонстрационный набор. Для реального исследования
# замените его вашим датасетом CLINC150/банковским датасетом.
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
    "cash_withdrawal": "Для снятия наличных воспользуйтесь банкоматом или обратитесь в отделение банка.",
    "cash_deposit": "Внести наличные можно в поддерживающем эту функцию банкомате или в отделении.",
    "cash_balance": "Проверить баланс можно в официальном приложении или интернет-банке.",
    "cash_transfer": "Перевод обычно доступен в приложении или интернет-банке. Перед подтверждением проверьте реквизиты получателя.",
    "cash_payment": "Платежи по счетам обычно доступны в разделе «Платежи» официального приложения.",
    "cash_card_lost": "Если карта потеряна, немедленно заблокируйте её через официальный банковский канал и свяжитесь с банком.",
    "cash_card_stolen": "Если карту украли, немедленно заблокируйте её и сообщите банку. При необходимости обратитесь в полицию.",
    "cash_card_damaged": "Свяжитесь с банком, чтобы уточнить возможность перевыпуска повреждённой карты.",
    "cash_card_delivery": "Статус доставки карты обычно можно проверить в приложении или через службу поддержки.",
    "cash_card_activate": "Активируйте карту только через официальное приложение, банкомат или инструкции банка.",
    "cash_pin_reset": "Изменить или восстановить PIN можно через официальные каналы банка. Никому не сообщайте свой PIN.",
    "cash_pin_blocked": "Обратитесь в банк через официальный канал, чтобы уточнить процедуру разблокировки PIN.",
    "cash_transaction_unknown": "Если вы не узнаёте операцию, заблокируйте карту при подозрении на мошенничество и немедленно сообщите банку.",
    "cash_transaction_dispute": "Оспорить операцию можно через официальный банк. Подготовьте дату и сумму операции, но не отправляйте здесь полные данные карты.",
    "cash_refund": "Срок возврата зависит от продавца и платёжной системы. Проверьте статус у продавца и в банке.",
    "cash_overdraft": "Проверьте детали операций и условия овердрафта в официальном приложении или обратитесь в банк.",
    "cash_fee": "Подробности комиссии обычно указаны в тарифах и выписке. Уточните назначение списания у банка.",
    "cash_interest": "Актуальные процентные ставки зависят от продукта и условий банка. Проверьте официальный тариф.",
    "cash_loan": "Условия кредита зависят от банка и вашей ситуации. Подайте заявку только через официальный канал.",
    "cash_loan_payment": "График и сумму платежа по кредиту проверьте в официальном приложении или договоре.",
    "cash_mortgage": "Условия ипотеки лучше уточнить на официальном сайте банка или у ипотечного консультанта.",
    "cash_credit_limit": "Возможность изменения кредитного лимита можно проверить в приложении или через банк.",
    "cash_credit_payment": "Сумму и дату платежа по кредитной карте проверьте в официальном приложении.",
    "cash_account_open": "Открыть счёт можно через официальный сайт, приложение или отделение банка.",
    "cash_account_close": "Для закрытия счёта обратитесь в банк и предварительно проверьте остаток и регулярные платежи.",
    "cash_account_statement": "Выписку обычно можно скачать в интернет-банке за нужный период.",
    "cash_account_details": "Реквизиты счёта можно найти в официальном приложении или банковских документах.",
    "cash_online_banking": "Проверьте интернет-соединение и используйте официальный сайт или приложение. Не переходите по подозрительным ссылкам.",
    "cash_password_reset": "Восстановите пароль только через официальный сайт или приложение банка.",
    "cash_branch_hours": "Часы работы зависят от отделения. Проверьте расписание на официальном сайте банка.",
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
                "response": "Я пока не могу уверенно определить запрос. Переформулируйте его или обратитесь в официальную службу поддержки банка.",
            }
        return {
            "intent": intent,
            "confidence": confidence,
            "status": "classified",
            "response": RESPONSES.get(intent, "Пожалуйста, обратитесь в банк через официальный канал."),
        }
